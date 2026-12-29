"""A dispatched photo search runs on the tenant's photo profile: the only one
it has deployed, else the configured default among several.

Tenants hold EmbeddingGemma 2 photos in the real Vespa; a stand-in for the
``vllm_omni_embed`` service answers each query text, and each query photo,
with the vector of the photo it names. No ColPali service is configured, so a
search that reached the ColPali profile would fail. Each search is recorded on
an ``ImageSearchAgent.process`` span, read from a tracer that keeps every
finished span in memory.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
import requests
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from PIL import Image

from cogniverse_core.common.models.model_loaders import OMNI_QUERY_PROMPT
from cogniverse_core.query.encoders import (
    EncoderUnavailableError,
    QueryEncoderFactory,
)
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.inference_specs import get_inference_service_spec
from cogniverse_foundation.telemetry.config import (
    BatchExportConfig,
    TelemetryConfig,
    TelemetryLevel,
)
from cogniverse_foundation.telemetry.manager import TelemetryManager
from cogniverse_foundation.telemetry.span_contract import OP_SEARCH
from cogniverse_runtime.admin import tenant_manager
from cogniverse_runtime.agent_dispatcher import AgentDispatcher
from tests.utils.vespa_test_helpers import (
    deploy_tenant_schema,
    make_config_manager,
    schema_full_name,
)

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

REPO = Path(__file__).resolve().parents[3]
SCHEMAS_DIR = REPO / "configs" / "schemas"
GEMMA_PHOTOS = "image_embeddinggemma2_sv"
DIM = get_inference_service_spec("vllm_omni_embed").output_dimension

# name -> (colour of the photo, dimensions its vector negates)
PHOTOS = {
    "lighthouse": ((250, 10, 10), []),
    "tram": ((10, 250, 10), list(range(0, 100))),
    "orchard": ((10, 10, 250), list(range(100, 300))),
}
QUERIES = {"a lighthouse at dusk": "lighthouse", "a red tram on a hill": "tram"}
NAME_OF_COLOUR = {colour: name for name, (colour, _) in PHOTOS.items()}


def _vector(name: str) -> np.ndarray:
    vector = np.ones(DIM, dtype=np.float64)
    vector[PHOTOS[name][1]] = -1.0
    return vector / np.linalg.norm(vector)


def _sign_bits(vector: np.ndarray) -> list[int]:
    return np.packbits(vector > 0).astype(np.int8).tolist()


def _photo(name: str) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), PHOTOS[name][0]).save(buffer, format="JPEG")
    return buffer.getvalue()


def _named_by_pixels(data: bytes) -> str:
    """The photo whose colour ``data`` shows, within JPEG's rounding."""
    pixel = Image.open(io.BytesIO(data)).convert("RGB").getpixel((8, 8))
    return min(
        NAME_OF_COLOUR.items(),
        key=lambda item: sum(abs(a - b) for a, b in zip(item[0], pixel)),
    )[1]


class _Omni:
    """``vllm_omni_embed``: a query text, or a query photo, answered with the
    vector of the photo it names. ``gate``, when set, holds each request until
    that many wait."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str]] = []
        self.gate: threading.Barrier | None = None
        self._lock = threading.Lock()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                status, payload = owner._answer(body["messages"][0]["content"])
                raw = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def _answer(self, content: list[dict]) -> tuple[int, dict]:
        [part] = content
        if part["type"] == "text":
            text = part["text"]
            query = text.removeprefix(OMNI_QUERY_PROMPT)
            if query == text or query not in QUERIES:
                return 400, {"error": f"unexpected query text {text!r}"}
            request = ("text", QUERIES[query])
        elif part["type"] == "image_url":
            data = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
            request = ("photo", _named_by_pixels(data))
        else:
            return 400, {"error": f"unexpected part {part['type']!r}"}
        with self._lock:
            self.requests.append(request)
        if self.gate is not None:
            self.gate.wait()
        return 200, {"data": [{"embedding": _vector(request[1]).tolist()}]}

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)


def _closed_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _feed_photos(shared_vespa, tenant: str, prefix: str) -> None:
    full = schema_full_name(GEMMA_PHOTOS, tenant)
    for name in PHOTOS:
        image_id = f"{prefix}{name}"
        response = requests.post(
            f"http://localhost:{shared_vespa['http_port']}/document/v1/image/"
            f"{full}/docid/{image_id}",
            json={
                "fields": {
                    "image_id": image_id,
                    "image_title": f"{name} photo",
                    "source_url": f"s3://corpus/photos/{image_id}.jpg",
                    "image_description": f"a photo of the {name}",
                    "embedding_binary": {"values": _sign_bits(_vector(name))},
                }
            },
            timeout=15,
        )
        assert response.status_code == 200, response.text[:300]


def _feed_colpali_photo(shared_vespa, schema: str, tenant: str) -> None:
    full = schema_full_name(schema, tenant)
    response = requests.post(
        f"http://localhost:{shared_vespa['http_port']}/document/v1/image/"
        f"{full}/docid/colpali_only",
        json={
            "fields": {
                "image_id": "colpali_only",
                "image_title": "lighthouse photo",
                "source_url": "s3://corpus/photos/colpali_only.jpg",
                "image_description": "a photo of the lighthouse",
                "embedding": {"blocks": {"0": [0.5] * 320}},
            }
        },
        timeout=15,
    )
    assert response.status_code == 200, response.text[:300]


def _wait_for_photos(shared_vespa, schema: str, expected: int) -> None:
    deadline = time.monotonic() + 60
    count = None
    while time.monotonic() < deadline:
        answer = requests.get(
            f"http://localhost:{shared_vespa['http_port']}/search/",
            params={"yql": f"select * from {schema} where true", "hits": 0},
            timeout=15,
        ).json()
        count = answer["root"]["fields"]["totalCount"]
        if count == expected:
            return
        time.sleep(0.5)
    pytest.fail(f"{schema} holds {count} photos, expected {expected}")


def _dispatcher(config_manager) -> AgentDispatcher:
    registry = MagicMock()
    registry.refresh = AsyncMock()
    return AgentDispatcher(
        agent_registry=registry,
        config_manager=config_manager,
        schema_loader=FilesystemSchemaLoader(SCHEMAS_DIR),
    )


@pytest.fixture(autouse=True)
def _telemetry_disabled():
    """The search backend opens spans; keep them off any collector."""
    import cogniverse_foundation.telemetry.manager as telemetry_manager_module
    from cogniverse_foundation.telemetry.config import TelemetryConfig
    from cogniverse_foundation.telemetry.manager import TelemetryManager

    installed = None
    if telemetry_manager_module._telemetry_manager is None:
        installed = TelemetryManager(TelemetryConfig(enabled=False))
        telemetry_manager_module._telemetry_manager = installed
    yield
    if telemetry_manager_module._telemetry_manager is installed:
        telemetry_manager_module._telemetry_manager = None


@pytest.fixture(scope="module")
def stack(shared_vespa):
    """Three tenants: two with photos on EmbeddingGemma 2, and one with no
    photos at all."""
    suffix = uuid.uuid4().hex[:8]
    tenants = {
        "gemma": f"photogemma{suffix}:unit",
        "other": f"photoother{suffix}:unit",
        "none": f"photonone{suffix}:unit",
    }
    omni = _Omni()
    config_manager = make_config_manager(
        shared_vespa, inference_service_urls={"vllm_omni_embed": omni.url}
    )
    held = (tenant_manager._config_manager, tenant_manager._schema_loader)
    tenant_manager.set_config_manager(config_manager)
    tenant_manager.set_schema_loader(FilesystemSchemaLoader(SCHEMAS_DIR))
    BackendRegistry._backend_instances.clear()
    QueryEncoderFactory._encoder_cache.clear()
    try:
        for name, prefix in (("gemma", ""), ("other", "other_")):
            deploy_tenant_schema(
                shared_vespa,
                tenant_id=tenants[name],
                base_schema_name=GEMMA_PHOTOS,
                config_manager=config_manager,
            )
            _feed_photos(shared_vespa, tenants[name], prefix)
            _wait_for_photos(
                shared_vespa, schema_full_name(GEMMA_PHOTOS, tenants[name]), 3
            )
        yield {
            "tenants": tenants,
            "omni": omni,
            "config_manager": config_manager,
            "dispatcher": _dispatcher(config_manager),
            "shared_vespa": shared_vespa,
        }
    finally:
        omni.close()
        tenant_manager._config_manager, tenant_manager._schema_loader = held
        BackendRegistry._backend_instances.clear()
        QueryEncoderFactory._encoder_cache.clear()


def _found(answer: dict) -> list[str]:
    return [result["image_id"] for result in answer["results"]]


def keep_spans(monkeypatch) -> InMemorySpanExporter:
    """Hand the dispatcher a telemetry manager whose tracer keeps every
    finished span."""
    manager = TelemetryManager(
        TelemetryConfig(
            enabled=True,
            otlp_endpoint="http://localhost:4317",
            service_name="dispatched-search-test",
            environment="test",
            level=TelemetryLevel.DETAILED,
            batch_config=BatchExportConfig(use_sync_export=True),
        )
    )
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("dispatched-search-test")
    manager._get_tracer_for_project = lambda tenant_id, project_name=None: tracer
    monkeypatch.setattr(
        "cogniverse_foundation.telemetry.manager.get_telemetry_manager",
        lambda: manager,
    )
    return exporter


def search_spans(exporter: InMemorySpanExporter, name: str) -> list[dict]:
    """What each finished span called ``name`` recorded, by tenant."""
    recorded = []
    for span in exporter.get_finished_spans():
        if span.name != name:
            continue
        attributes = dict(span.attributes)
        rows = json.loads(attributes.get("output.value", "null"))
        recorded.append(
            {
                "tenant": attributes["tenant.id"],
                "query": attributes.get("input.value"),
                "operation": attributes.get("operation"),
                "modality": attributes.get("modality"),
                "found": rows
                and [
                    (row["document_id"], row["score"], row["source_title"])
                    for row in rows
                ],
                "status": span.status.status_code.name,
            }
        )
    return sorted(recorded, key=lambda span: span["tenant"])


def _hits(answer: dict) -> list[tuple]:
    """A reply's hits as its span records them."""
    return [
        (result["image_id"], result["relevance_score"], result["title"])
        for result in answer["results"]
    ]


@pytest.fixture
def spans(monkeypatch):
    # The manager is one per process: start from none so this test's is built.
    TelemetryManager.reset()
    yield keep_spans(monkeypatch)
    TelemetryManager.reset()


PHOTO_SPAN = "ImageSearchAgent.process"


def test_a_text_photo_search_is_recorded_on_its_span(stack, spans):
    dispatcher, tenant = stack["dispatcher"], stack["tenants"]["gemma"]

    answer = asyncio.run(
        dispatcher._execute_image_search_task("a red tram on a hill", tenant, 5)
    )

    assert _found(answer) == ["tram", "lighthouse", "orchard"]
    assert [hit[2] for hit in _hits(answer)] == [
        "tram photo",
        "lighthouse photo",
        "orchard photo",
    ]
    assert search_spans(spans, PHOTO_SPAN) == [
        {
            "tenant": tenant,
            "query": "a red tram on a hill",
            "operation": OP_SEARCH,
            "modality": "image",
            "found": _hits(answer),
            "status": "UNSET",
        }
    ]


def test_a_photo_query_is_recorded_on_its_span_with_no_query_text(stack, spans):
    dispatcher, tenant = stack["dispatcher"], stack["tenants"]["gemma"]

    answer = asyncio.run(
        dispatcher._execute_image_search_task(
            "caption", tenant, 5, image_b64=base64.b64encode(_photo("tram")).decode()
        )
    )

    assert _found(answer) == ["tram", "lighthouse", "orchard"]
    assert search_spans(spans, PHOTO_SPAN) == [
        {
            "tenant": tenant,
            "query": "",
            "operation": OP_SEARCH,
            "modality": "image",
            "found": _hits(answer),
            "status": "UNSET",
        }
    ]


def test_two_tenants_searched_together_are_each_recorded_with_their_own_photos(
    stack, spans
):
    dispatcher, tenants = stack["dispatcher"], stack["tenants"]
    stack["omni"].gate = threading.Barrier(2, timeout=60)

    async def both():
        return await asyncio.gather(
            dispatcher._execute_image_search_task(
                "a red tram on a hill", tenants["gemma"], 5
            ),
            dispatcher._execute_image_search_task(
                "a lighthouse at dusk", tenants["other"], 5
            ),
        )

    try:
        gemma, other = asyncio.run(both())
    finally:
        stack["omni"].gate = None

    assert (_found(gemma), _found(other)) == (
        ["tram", "lighthouse", "orchard"],
        ["other_lighthouse", "other_tram", "other_orchard"],
    )
    assert search_spans(spans, PHOTO_SPAN) == sorted(
        (
            {
                "tenant": tenant,
                "query": query,
                "operation": OP_SEARCH,
                "modality": "image",
                "found": _hits(answer),
                "status": "UNSET",
            }
            for tenant, query, answer in (
                (tenants["gemma"], "a red tram on a hill", gemma),
                (tenants["other"], "a lighthouse at dusk", other),
            )
        ),
        key=lambda span: span["tenant"],
    )


def test_a_tenant_without_photos_opens_no_search_span(stack, spans):
    tenant = stack["tenants"]["none"]

    answer = asyncio.run(
        stack["dispatcher"]._execute_image_search_task(
            "a lighthouse at dusk", tenant, 5
        )
    )

    assert answer["message"] == f"No image content indexed for tenant '{tenant}'"
    assert search_spans(spans, PHOTO_SPAN) == []


def test_a_text_search_on_gemma2_photos_ranks_the_photo_it_describes_first(stack):
    dispatcher, tenant = stack["dispatcher"], stack["tenants"]["gemma"]

    lighthouse = asyncio.run(
        dispatcher._execute_image_search_task("a lighthouse at dusk", tenant, 5)
    )
    tram = asyncio.run(
        dispatcher._execute_image_search_task("a red tram on a hill", tenant, 5)
    )

    assert {key: lighthouse[key] for key in ("status", "agent", "message")} == {
        "status": "success",
        "agent": "image_search_agent",
        "message": "Found 3 images for 'a lighthouse at dusk'",
    }
    assert _found(lighthouse) == ["lighthouse", "tram", "orchard"]
    assert _found(tram) == ["tram", "lighthouse", "orchard"]
    first = lighthouse["results"][0]
    assert (first["image_url"], first["title"], first["description"]) == (
        "s3://corpus/photos/lighthouse.jpg",
        "lighthouse photo",
        "a photo of the lighthouse",
    )


def test_an_answer_reads_each_found_photo_as_an_image(stack):
    dispatcher, tenant = stack["dispatcher"], stack["tenants"]["gemma"]
    query = "a red tram on a hill"

    async def read():
        found = await dispatcher._execute_image_search_task(query, tenant, 5)
        return await dispatcher._resolve_answer_search_results(
            query, tenant, {"search_results": found["results"]}, top_k=5
        )

    assert [
        (hit["title"], hit["content_type"], hit["description"])
        for hit in asyncio.run(read()).hits
    ] == [
        (f"{name} photo", "image", f"a photo of the {name}")
        for name in ("tram", "lighthouse", "orchard")
    ]


def test_a_photo_finds_itself_first_on_gemma2_photos(stack):
    dispatcher, tenant = stack["dispatcher"], stack["tenants"]["gemma"]
    sent = len(stack["omni"].requests)

    answer = asyncio.run(
        dispatcher._execute_image_search_task(
            "", tenant, 5, image_b64=base64.b64encode(_photo("tram")).decode()
        )
    )

    assert answer["message"] == "Found 3 images matching the supplied image"
    assert _found(answer) == ["tram", "lighthouse", "orchard"]
    assert stack["omni"].requests[sent:] == [("photo", "tram")]


@pytest.mark.colpali
def test_a_tenant_with_colpali_and_gemma2_photos_is_searched_on_its_default(stack):
    shared_vespa, tenant = (
        stack["shared_vespa"],
        f"photoboth{uuid.uuid4().hex[:8]}:unit",
    )
    for schema in ("image_colpali_mv", GEMMA_PHOTOS):
        deploy_tenant_schema(
            shared_vespa,
            tenant_id=tenant,
            base_schema_name=schema,
            config_manager=stack["config_manager"],
        )
    _feed_photos(shared_vespa, tenant, "both_")
    _feed_colpali_photo(shared_vespa, "image_colpali_mv", tenant)
    _wait_for_photos(shared_vespa, schema_full_name(GEMMA_PHOTOS, tenant), 3)
    _wait_for_photos(shared_vespa, schema_full_name("image_colpali_mv", tenant), 1)

    answer = asyncio.run(
        stack["dispatcher"]._execute_image_search_task(
            "a lighthouse at dusk", tenant, 5
        )
    )

    assert _found(answer) == ["both_lighthouse", "both_tram", "both_orchard"]


def test_a_tenant_without_photos_is_answered_with_none(stack):
    tenant = stack["tenants"]["none"]

    answer = asyncio.run(
        stack["dispatcher"]._execute_image_search_task(
            "a lighthouse at dusk", tenant, 5
        )
    )

    assert answer == {
        "status": "success",
        "agent": "image_search_agent",
        "message": f"No image content indexed for tenant '{tenant}'",
        "results_count": 0,
        "results": [],
    }


def test_two_tenants_searched_together_each_get_their_own_photos(stack):
    dispatcher, tenants = stack["dispatcher"], stack["tenants"]
    stack["omni"].gate = threading.Barrier(2, timeout=60)

    async def both():
        return await asyncio.gather(
            dispatcher._execute_image_search_task(
                "a red tram on a hill", tenants["gemma"], 5
            ),
            dispatcher._execute_image_search_task(
                "a lighthouse at dusk", tenants["other"], 5
            ),
        )

    try:
        gemma, other = asyncio.run(both())
    finally:
        stack["omni"].gate = None

    assert _found(gemma) == ["tram", "lighthouse", "orchard"]
    assert _found(other) == ["other_lighthouse", "other_tram", "other_orchard"]


def test_a_down_embedding_service_fails_the_search_naming_it(stack, spans):
    down = f"http://127.0.0.1:{_closed_port()}"
    config_manager = make_config_manager(
        stack["shared_vespa"], inference_service_urls={"vllm_omni_embed": down}
    )
    BackendRegistry._backend_instances.clear()
    QueryEncoderFactory._encoder_cache.clear()
    try:
        with pytest.raises(EncoderUnavailableError) as failure:
            asyncio.run(
                _dispatcher(config_manager)._execute_image_search_task(
                    "a lighthouse at dusk", stack["tenants"]["gemma"], 5
                )
            )
    finally:
        # The system config lives in the shared store: give it back the
        # stand-in's address for the module's other tests.
        make_config_manager(
            stack["shared_vespa"],
            inference_service_urls={"vllm_omni_embed": stack["omni"].url},
        )
        BackendRegistry._backend_instances.clear()
        QueryEncoderFactory._encoder_cache.clear()

    assert (type(failure.value).__name__, str(failure.value).split(": ")[:3]) == (
        "EncoderUnavailableError",
        [
            "Query encoder for profile 'image_embeddinggemma2_sv' is unavailable "
            f"— inference service 'vllm_omni_embed' at {down} did not serve the "
            "request",
            "InferenceServiceUnavailableError",
            f"vllm_omni_embed at {down} did not answer",
        ],
    )
    assert search_spans(spans, PHOTO_SPAN) == [
        {
            "tenant": stack["tenants"]["gemma"],
            "query": None,
            "operation": None,
            "modality": None,
            "found": None,
            "status": "ERROR",
        }
    ]
