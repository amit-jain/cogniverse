"""A reply over a tenant's video and its photos merges them by score.

A test-owned Vespa holds the tenant's config, schema registry and adapter
registry, and one video chunk and one unrelated photo, each embedded by the
cluster's EmbeddingGemma 2 service and fed through the tenant's ingestion
backend. The router and GLiNER answer from recordings through the production
clients over HTTP. Every question is embedded by the same cluster service,
reached through a relay that keeps the vector each request was answered with.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import requests

from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_core.common.models.model_loaders import (
    OMNI_QUERY_PROMPT,
    ModelLoaderFactory,
    media_duration_seconds,
)
from cogniverse_core.common.router_vocabulary import ROUTER_QUERY_PREFIX
from cogniverse_core.common.tenant_utils import canonical_tenant_id
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import (
    BackendProfileConfig,
    RoutingConfigUnified,
    SystemConfig,
)
from cogniverse_runtime.admin import tenant_manager
from cogniverse_runtime.agent_dispatcher import AgentDispatcher
from cogniverse_sdk.document import ContentType, Document, ProcessingStatus
from cogniverse_vespa.config.config_store import VespaConfigStore
from cogniverse_vespa.search_backend import FLOAT_BINARY_SIMILARITY_FEATURE
from tests.runtime.integration.test_wiki_beside_routed_search import (
    _adapter,
    _wait_for_documents,
)
from tests.utils.recorded_endpoints import (
    recorded_gliclass_router,
    recorded_gliner_client,
)
from tests.utils.vespa_docker import VespaDockerManager

pytestmark = [pytest.mark.integration, pytest.mark.no_shared_vespa]

_REPO_ROOT = Path(__file__).resolve().parents[3]
SCHEMAS_DIR = _REPO_ROOT / "configs" / "schemas"
_SHIPPED = json.loads((_REPO_ROOT / "configs" / "config.json").read_text())
_PROFILES = _SHIPPED["backend"]["profiles"]
VIDEO_PROFILE = _SHIPPED["backend"]["default_profiles"]["video"]["profile"]
PHOTO_PROFILE = _SHIPPED["backend"]["default_profiles"]["image"]["profile"]
VIDEO_SCHEMA = _PROFILES[VIDEO_PROFILE]["schema_name"]
PHOTO_SCHEMA = _PROFILES[PHOTO_PROFILE]["schema_name"]
# The shipped video and photo profiles share their model and its service.
[MODEL] = {
    _PROFILES[name]["embedding_model"] for name in (VIDEO_PROFILE, PHOTO_PROFILE)
}
[OMNI_SERVICE] = {
    _PROFILES[name]["inference_services"]["embedding"]
    for name in (VIDEO_PROFILE, PHOTO_PROFILE)
}
_SERVICE_URLS = {
    service: "http://inference.invalid"
    for data in _PROFILES.values()
    for service in [(data.get("inference_services") or {}).get("embedding")]
    if service
}

TENANT = "mediamerge:both"

# A man building a fire from logs, and a still of a discus thrower.
VIDEO_FILE = _REPO_ROOT / "tests/system/resources/videos/v_-D1gdv_gQyw.mp4"
PHOTO_FILE = _REPO_ROOT / "tests/fixtures/model_references/face_embed/crowd_5_faces.jpg"
VIDEO_ID = "fire_from_logs"
PHOTO_ID = "discus_thrower"

VIDEO_QUESTION = "a man building a fire from logs outdoors"
PHOTO_QUESTION = "discus thrower spinning in the throwing circle"
# The router sends each question to the other source and leaves it unbound,
# so the source holding what it asks for is the one searched beside.
ANSWERS = {
    f"{ROUTER_QUERY_PREFIX}{VIDEO_QUESTION}": {"image": 0.60, "video": 0.40},
    f"{ROUTER_QUERY_PREFIX}{PHOTO_QUESTION}": {"video": 0.60, "image": 0.40},
}
# A score Vespa sums in single precision against the same sum made here.
FLOAT32_SUM = 1e-6


class _RelayedEmbedder:
    """Forwards each request to the cluster's embedder and keeps the vector
    every text was answered with, in the order answered."""

    def __init__(self, endpoint) -> None:
        self._answers: dict[str, list[np.ndarray]] = {}
        self._lock = threading.Lock()
        relay = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                answer = requests.post(
                    f"{endpoint.base_url}{self.path}",
                    data=body,
                    headers={"Content-Type": "application/json", **endpoint.headers},
                    timeout=300,
                )
                if answer.status_code == 200:
                    relay._keep(json.loads(body), answer.json())
                self.send_response(answer.status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(answer.content)))
                self.end_headers()
                self.wfile.write(answer.content)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def _keep(self, request: dict, answer: dict) -> None:
        [part] = request["messages"][0]["content"]
        if part["type"] != "text":
            return
        vector = np.asarray(answer["data"][0]["embedding"], dtype=np.float32)
        with self._lock:
            self._answers.setdefault(part["text"], []).append(
                vector / float(np.linalg.norm(vector))
            )

    def question_vectors(self, question: str) -> list[np.ndarray]:
        """The unit vectors ``question`` was embedded to, oldest first."""
        with self._lock:
            return list(self._answers.get(f"{OMNI_QUERY_PROMPT}{question}", []))

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(10)


@dataclasses.dataclass
class Stack:
    config_manager: ConfigManager
    schema_loader: FilesystemSchemaLoader
    adapters: object
    vectors: dict
    embedder: _RelayedEmbedder


def _embedder(endpoint, profile_name: str):
    profile = _PROFILES[profile_name]
    return ModelLoaderFactory.create_loader(
        profile["embedding_model"],
        {
            "model_loader": profile["model_loader"],
            "remote_inference_url": endpoint.base_url,
            "modalities": profile["modalities"],
        },
        _resolved_headers=endpoint.headers,
    ).load_model()[0]


def _video_chunk(vector: np.ndarray, end_time: float) -> Document:
    document = Document(
        id=f"{VIDEO_ID}_0000",
        content_type=ContentType.VIDEO,
        content_id=VIDEO_ID,
        status=ProcessingStatus.COMPLETED,
    )
    document.add_embedding("embedding", vector, {"type": "float", "raw": True})
    document.add_metadata("video_id", VIDEO_ID)
    document.add_metadata("video_title", VIDEO_FILE.name)
    document.add_metadata("source_url", f"s3://corpus/videos/{VIDEO_FILE.name}")
    document.add_metadata("segment_index", 0)
    document.add_metadata("start_time", 0.0)
    document.add_metadata("end_time", end_time)
    return document


def _photo(vector: np.ndarray) -> Document:
    document = Document(
        id=f"{PHOTO_ID}_seg_0",
        content_type=ContentType.VIDEO,
        content_id=PHOTO_ID,
        status=ProcessingStatus.COMPLETED,
    )
    document.add_embedding("embedding", vector, {"type": "float", "raw": True})
    document.add_metadata("video_id", PHOTO_ID)
    document.add_metadata("video_title", PHOTO_FILE.name)
    document.add_metadata("source_url", f"s3://corpus/photos/{PHOTO_FILE.name}")
    return document


def _float_binary_similarity(question: np.ndarray, stored: np.ndarray) -> float:
    """The question's vector against the sign bits Vespa stores of ``stored``."""
    signs = 2.0 * np.unpackbits(np.packbits(stored > 0)).astype(np.float32) - 1.0
    return float(np.dot(question, signs))


@pytest.fixture(scope="module")
def services():
    with (
        recorded_gliclass_router(ANSWERS) as (router, _),
        recorded_gliner_client(
            [], model_name=RoutingConfigUnified(tenant_id=TENANT).gliner_model
        ) as gliner,
    ):
        yield {"router_url": router._url, "gliner_url": gliner._url}


@pytest.fixture(scope="module")
def media_vespa():
    """A Vespa this module owns, carrying the metadata schemas."""
    from cogniverse_vespa.metadata_schemas import (
        create_adapter_registry_schema,
        create_config_metadata_schema,
        create_organization_metadata_schema,
        create_tenant_metadata_schema,
    )
    from cogniverse_vespa.vespa_schema_manager import VespaSchemaManager
    from tests.conftest import _shared_vespa_application_package

    manager = VespaDockerManager()
    info = manager.start_container(f"media-merge-{uuid.uuid4().hex}")
    try:
        manager.wait_for_config_ready(info)
        package = _shared_vespa_application_package(
            [
                create_organization_metadata_schema(),
                create_tenant_metadata_schema(),
                create_config_metadata_schema(),
                create_adapter_registry_schema(),
            ]
        )
        VespaSchemaManager(
            backend_endpoint="http://localhost", backend_port=info["config_port"]
        )._deploy_package(lambda: package)
        manager.wait_for_application_ready(info)
        yield info
    finally:
        manager.stop_container(info)


@pytest.fixture(scope="module")
def stack(media_vespa, services, remote_inference):
    from cogniverse_core.adapters import AdapterRegistry
    from cogniverse_runtime.ingestion.processors.embedding_generator.backend_factory import (
        BackendFactory,
    )
    from cogniverse_vespa.registry.adapter_store import VespaAdapterStore

    http_port = media_vespa["http_port"]
    omni = remote_inference.resolve(OMNI_SERVICE)
    embedder = _RelayedEmbedder(omni)
    BackendRegistry.clear_instances()
    config_manager = ConfigManager(
        store=VespaConfigStore(backend_url="http://localhost", backend_port=http_port)
    )
    config_manager.set_system_config(
        SystemConfig(
            backend_url="http://localhost",
            backend_port=http_port,
            inference_service_urls={
                **_SERVICE_URLS,
                OMNI_SERVICE: embedder.url,
                "gliclass": services["router_url"],
                "gliner": services["gliner_url"],
            },
        )
    )
    schema_loader = FilesystemSchemaLoader(SCHEMAS_DIR)
    previous = (tenant_manager._config_manager, tenant_manager._schema_loader)
    tenant_manager.set_config_manager(config_manager)
    tenant_manager.set_schema_loader(schema_loader)
    adapters = AdapterRegistry(
        store=VespaAdapterStore(backend_url="http://localhost", backend_port=http_port)
    )
    try:
        for name in (VIDEO_PROFILE, PHOTO_PROFILE):
            config_manager.add_backend_profile(
                BackendProfileConfig.from_dict(name, _PROFILES[name]), tenant_id=TENANT
            )
        backend = BackendFactory.create(
            "vespa",
            TENANT,
            {},
            config_manager=config_manager,
            schema_loader=schema_loader,
        )
        backend.schema_registry.deploy_schemas(TENANT, [VIDEO_SCHEMA, PHOTO_SCHEMA])

        video_embedder = _embedder(omni, VIDEO_PROFILE)
        photo_embedder = _embedder(omni, PHOTO_PROFILE)
        end_time = media_duration_seconds(VIDEO_FILE)
        vectors = {
            "video": np.asarray(
                video_embedder.process_video_segment(VIDEO_FILE, 0.0, end_time)[
                    "embeddings_np"
                ]
            ).reshape(-1),
            "image": np.asarray(photo_embedder.embed_image(PHOTO_FILE)).reshape(-1),
        }
        safe = canonical_tenant_id(TENANT).replace(":", "_")
        for schema, document in (
            (VIDEO_SCHEMA, _video_chunk(vectors["video"], end_time)),
            (PHOTO_SCHEMA, _photo(vectors["image"])),
        ):
            fed = backend.ingest_documents([document], schema)
            assert (fed["success_count"], fed["failed_documents"]) == (1, [])
            _wait_for_documents(http_port, f"{schema}_{safe}", 1)
        _adapter(adapters, TENANT)
        yield Stack(
            config_manager=config_manager,
            schema_loader=schema_loader,
            adapters=adapters,
            vectors=vectors,
            embedder=embedder,
        )
    finally:
        embedder.close()
        tenant_manager.set_config_manager(previous[0])
        tenant_manager.set_schema_loader(previous[1])
        BackendRegistry.clear_instances()


def _dispatcher(stack: Stack) -> AgentDispatcher:
    """A dispatcher serving the shipped gateway, video and photo agents."""
    from cogniverse_agents.adapter_loader import ActiveAdapterResolver

    registry = AgentRegistry(tenant_id=TENANT, config_manager=stack.config_manager)
    for name in (
        "gateway_agent",
        "search_plan_agent",
        "cited_answer_agent",
        "search_agent",
        "image_search_agent",
    ):
        entry = _SHIPPED["agents"][name]
        registry.register_agent(
            AgentEndpoint(
                name=name,
                url=entry["url"],
                capabilities=list(entry["capabilities"]),
                modalities=list(entry.get("modalities", [])),
                streams_answer_tokens=entry.get("streams_answer_tokens", False),
            )
        )
    dispatcher = AgentDispatcher(
        agent_registry=registry,
        config_manager=stack.config_manager,
        schema_loader=stack.schema_loader,
    )
    dispatcher._adapter_resolver = ActiveAdapterResolver(
        registry_factory=lambda: stack.adapters, ttl_s=0.0
    )
    return dispatcher


def _tagged(hit: dict, source: str, reply: dict) -> dict:
    """``hit`` as a merged reply carries it: tagged with the source it came
    from and the span of the search that returned it."""
    return {"source": source, "span_id": reply.get("span_id"), **hit}


def _found(reply: dict) -> list:
    """Each hit of ``reply`` as (source, id, the score it was ranked by)."""
    return [
        (
            hit["source"],
            (
                hit["metadata"]["video_id"]
                if hit["source"] == "video"
                else hit["image_id"]
            ),
            hit["score"] if hit["source"] == "video" else hit["relevance_score"],
        )
        for hit in reply["results"]
    ]


def _scale(value: float) -> dict:
    return {"model": MODEL, "measure": FLOAT_BINARY_SIMILARITY_FEATURE, "value": value}


async def test_a_video_and_a_photo_search_report_the_score_of_one_scale(stack):
    """Each hit's similarity is the vector its search embedded the question
    to against the sign bits of the vector fed for it, which is also what
    ranks it."""
    dispatcher = _dispatcher(stack)
    embedded = len(stack.embedder.question_vectors(VIDEO_QUESTION))

    videos = await dispatcher._execute_search_task(
        VIDEO_QUESTION, TENANT, 10, modality="video", agent_name="search_agent"
    )
    photos = await dispatcher._execute_image_search_task(VIDEO_QUESTION, TENANT, 10)

    [video], [photo] = videos["results"], photos["results"]
    assert (video["metadata"]["video_id"], photo["image_id"]) == (VIDEO_ID, PHOTO_ID)
    assert (video["similarity"], photo["similarity"]) == (
        _scale(video["score"]),
        _scale(photo["relevance_score"]),
    )
    for_video, for_photo = stack.embedder.question_vectors(VIDEO_QUESTION)[embedded:]
    assert [video["score"], photo["relevance_score"]] == pytest.approx(
        [
            _float_binary_similarity(for_video, stack.vectors["video"]),
            _float_binary_similarity(for_photo, stack.vectors["image"]),
        ],
        rel=FLOAT32_SUM,
    )
    assert video["score"] > photo["relevance_score"]


async def test_a_video_question_routed_to_the_photos_puts_the_video_first(stack):
    dispatcher = _dispatcher(stack)

    reply = await dispatcher._execute_gateway_task(VIDEO_QUESTION, {}, TENANT)

    assert (reply["gateway"]["router_decision"], reply["gateway"]["routed_to"]) == (
        "top2",
        "image_search_agent",
    )
    photos, [videos] = reply["downstream_result"], reply["searched_with"]
    [photo], [video] = photos["results"], videos["results"]
    assert videos["source"] == "video"
    assert reply["results"] == [
        _tagged(video, "video", videos),
        _tagged(photo, "image", photos),
    ]
    found = _found(reply)
    assert [(source, item) for source, item, _ in found] == [
        ("video", VIDEO_ID),
        ("image", PHOTO_ID),
    ]
    assert [hit["similarity"] for hit in reply["results"]] == [
        _scale(score) for _, _, score in found
    ]
    assert found[0][2] > found[1][2]


async def test_a_photo_question_routed_to_the_video_puts_the_photo_first(stack):
    dispatcher = _dispatcher(stack)

    reply = await dispatcher._execute_gateway_task(PHOTO_QUESTION, {}, TENANT)

    assert (reply["gateway"]["router_decision"], reply["gateway"]["routed_to"]) == (
        "top2",
        "search_agent",
    )
    videos, [photos] = reply["downstream_result"], reply["searched_with"]
    [video], [photo] = videos["results"], photos["results"]
    assert photos["source"] == "image"
    assert reply["results"] == [
        _tagged(photo, "image", photos),
        _tagged(video, "video", videos),
    ]
    found = _found(reply)
    assert [(source, item) for source, item, _ in found] == [
        ("image", PHOTO_ID),
        ("video", VIDEO_ID),
    ]
    assert [hit["similarity"] for hit in reply["results"]] == [
        _scale(score) for _, _, score in found
    ]
    assert found[0][2] > found[1][2]


async def test_concurrent_questions_each_get_their_own_order(stack):
    dispatcher = _dispatcher(stack)
    questions = [VIDEO_QUESTION, PHOTO_QUESTION] * 4

    replies = await asyncio.gather(
        *(
            dispatcher._execute_gateway_task(question, {}, TENANT)
            for question in questions
        )
    )

    by_question = {
        VIDEO_QUESTION: [("video", VIDEO_ID), ("image", PHOTO_ID)],
        PHOTO_QUESTION: [("image", PHOTO_ID), ("video", VIDEO_ID)],
    }
    assert [
        [(source, item) for source, item, _ in _found(reply)] for reply in replies
    ] == [by_question[question] for question in questions]
