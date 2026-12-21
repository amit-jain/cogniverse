"""A content node past its memory feed-block limit refuses feeds and keeps
answering search.

A private Vespa container with a 6 GiB memory limit, set up through the
production deploy path, so the deployed services.xml is the one
``build_services_config`` builds. The node is then redeployed with the limit
lowered below what its search process already holds, which is the state a
full index reaches: the cluster controller blocks feeding, and every write
names the memory limit.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import platform
import re
import subprocess
import threading
import time
import uuid
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
import requests

import cogniverse_vespa.vespa_schema_manager as vespa_schema_manager
from cogniverse_agents.image_search_agent import ImageSearchAgent, ImageSearchDeps
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_runtime.ingestion.processors.embedding_generator.embedding_generator_impl import (
    EmbeddingGeneratorImpl,
    FeedBatches,
)
from cogniverse_runtime.routers.health import _backend_reachable
from cogniverse_sdk.document import ContentType, Document, ProcessingStatus
from cogniverse_vespa.vespa_schema_manager import (
    FEED_BLOCK_MEMORY_LIMIT,
    services_tuning_current,
)
from tests.fixtures.shipped_config import shipped_profiles_config
from tests.utils.vespa_test_helpers import (
    deploy_tenant_schema,
    make_config_manager,
    schema_full_name,
    stored_document_ids,
)

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

BASE_SCHEMA = "image_embeddinggemma2_sv"
SCHEMAS_DIR = Path("configs/schemas")
CONTAINER_MEMORY = "6g"
# Below the 2.2% of 6 GiB a freshly started search process holds.
BLOCKING_LIMIT = 0.01
RUN = uuid.uuid4().hex[:6]
WRITER = f"fullidx{RUN}"
READER = f"reader{RUN}"
PRUNED = f"pruned{RUN}"
REFUSED_IDS = ["x0", "x1", "x2"]
ALPHA_AXIS = 0
BETA_AXIS = 100


def _refusal(doc_id: str) -> re.Pattern:
    """The error the ingestion client records for one document the blocked
    node refused (Vespa 8.668.5)."""
    return re.compile(
        r"HTTP 599: \{'Exception': \"\[UNKNOWN\(251009\) @ "
        r"tcp/(?P<host>[0-9a-f]{12}):19115/default\]: ReturnCode\(NO_SPACE, "
        r"External feed is blocked due to resource exhaustion: in content "
        r"cluster 'cogniverse_content': memory on node 0 \[(?P=host)\] is "
        r"\d+\.\d% full \(the configured limit is 1\.0%\)\. See "
        r"https://docs\.vespa\.ai/en/writing/feed-block\.html\) \", "
        rf"'id': '{doc_id}', 'message': 'Exception during feed_data_point'\}}"
    )


def _axis_embedding(axis: int) -> np.ndarray:
    emb = np.zeros(768, dtype=np.float32)
    emb[axis] = 1.0
    return emb


def _image(image_id: str, axis: int) -> Document:
    doc = Document(
        id=image_id,
        content_type=ContentType.IMAGE,
        content_id=image_id,
        status=ProcessingStatus.COMPLETED,
    )
    doc.add_embedding(
        "embedding", _axis_embedding(axis), {"type": "float", "raw": True}
    )
    doc.add_metadata("image_id", image_id)
    doc.add_metadata("image_title", image_id)
    return doc


def _proton_pid(container: str) -> str:
    return subprocess.run(
        ["docker", "exec", container, "pgrep", "-f", "vespa-proton-bin"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    ).stdout.strip()


def _effective_memory_limit(container: str) -> float:
    raw = subprocess.run(
        [
            "docker",
            "exec",
            container,
            "vespa-get-config",
            "-j",
            "-n",
            "vespa.config.content.fleetcontroller",
            "-i",
            "admin/cluster-controllers/0/components/"
            "clustercontroller-cogniverse_content-configurer",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    ).stdout
    return json.loads(raw)["cluster_feed_block_limit"]["memory"]


def _live_services_xml(config_port: int) -> str:
    response = requests.get(
        f"http://localhost:{config_port}/application/v2/tenant/default/"
        "application/default/environment/prod/region/default/instance/default/"
        "content/services.xml",
        timeout=10,
    )
    response.raise_for_status()
    return response.text


def _backend(vespa: dict, tenant: str):
    return BackendRegistry.get_instance().get_ingestion_backend(
        name="vespa",
        tenant_id=tenant,
        config={
            "backend": {
                "url": "http://localhost",
                "config_port": vespa["config_port"],
                "port": vespa["http_port"],
            }
        },
        config_manager=make_config_manager(vespa),
        schema_loader=FilesystemSchemaLoader(SCHEMAS_DIR),
    )


def _agent(vespa: dict, tenant: str) -> ImageSearchAgent:
    return ImageSearchAgent(
        deps=ImageSearchDeps(
            vespa_endpoint=f"http://localhost:{vespa['http_port']}",
            tenant_id=tenant,
            image_profile=BASE_SCHEMA,
            image_schema=BASE_SCHEMA,
            deployed_image_schema=True,
            encoder_config=shipped_profiles_config(),
            schema_loader=FilesystemSchemaLoader(SCHEMAS_DIR),
            config_manager=make_config_manager(vespa),
            backend_config={
                "url": "http://localhost",
                "port": vespa["http_port"],
                "config_port": vespa["config_port"],
                "schema_name": BASE_SCHEMA,
                "backend": shipped_profiles_config()["backend"],
            },
        )
    )


def _ranked(agent: ImageSearchAgent, axis: int) -> list[str]:
    hits = asyncio.run(
        agent._search_backend_mode(
            "", strategy=None, limit=10, query_embeddings=_axis_embedding(axis)
        )
    )
    return [hit.image_id for hit in hits]


def _feed_until_stored(backend, docs: list[Document]) -> None:
    """Feed ``docs`` until all land; a schema is feedable only once its
    content node activates it."""
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        result = backend.ingest_documents(docs, BASE_SCHEMA)
        if result["success_count"] == len(docs):
            return
        time.sleep(2)
    pytest.fail(f"{[d.id for d in docs]} not feedable within 180s: {result}")


def _wait_until_ranked(agent: ImageSearchAgent, axis: int, expected: list[str]):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if _ranked(agent, axis) == expected:
            return
        time.sleep(1)
    pytest.fail(f"{expected} never ranked for axis {axis}")


@pytest.fixture(scope="module")
def full_index():
    from cogniverse_vespa.metadata_schemas import (
        create_adapter_registry_schema,
        create_config_metadata_schema,
        create_organization_metadata_schema,
        create_tenant_metadata_schema,
    )
    from tests.conftest import (
        _shared_vespa_application_package,
        _shared_vespa_run_args,
        _vespa_wait_for_config_ready,
        _vespa_wait_for_data_port_ready,
        _vespa_wait_for_query_ready,
    )
    from tests.utils.docker_utils import start_docker_container_with_port_retry

    machine = platform.machine().lower()
    docker_platform = (
        "linux/arm64" if machine in ("arm64", "aarch64") else "linux/amd64"
    )
    container, http_port, config_port = start_docker_container_with_port_retry(
        "tests.backends.integration.test_memory_feed_block",
        name_prefix="memory-feed-block",
        image="vespaengine/vespa:8.668.5",
        container_ports=(8080, 19071),
        extra_run_args=_shared_vespa_run_args(
            owner_pid=os.getpid(), docker_platform=docker_platform
        )
        + [f"--memory={CONTAINER_MEMORY}"],
        max_attempts=5,
    )
    try:
        if not _vespa_wait_for_config_ready(config_port, timeout=180):
            pytest.fail(f"config server (port {config_port}) not ready")
        time.sleep(10)

        def metadata_schemas() -> list:
            return [
                create_organization_metadata_schema(),
                create_tenant_metadata_schema(),
                create_config_metadata_schema(),
                create_adapter_registry_schema(),
            ]

        vespa_schema_manager.VespaSchemaManager(
            backend_endpoint="http://localhost", backend_port=config_port
        )._deploy_package(lambda: _shared_vespa_application_package(metadata_schemas()))
        if not _vespa_wait_for_data_port_ready(http_port, timeout=180):
            pytest.fail(f"data port {http_port} not ready")
        if not _vespa_wait_for_query_ready(http_port, timeout=180):
            pytest.fail(f"content cluster (port {http_port}) not ready")
        vespa = {
            "http_port": http_port,
            "config_port": config_port,
            "container_name": container,
        }

        for tenant in (WRITER, READER, PRUNED):
            deploy_tenant_schema(vespa, tenant_id=tenant, base_schema_name=BASE_SCHEMA)
        deployed_services = _live_services_xml(config_port)
        deployed_limit = _effective_memory_limit(container)

        backends = {t: _backend(vespa, t) for t in (WRITER, READER, PRUNED)}
        _feed_until_stored(backends[WRITER], [_image("img-before", ALPHA_AXIS)])
        _feed_until_stored(
            backends[READER],
            [_image("img-r-alpha", ALPHA_AXIS), _image("img-r-beta", BETA_AXIS)],
        )
        _feed_until_stored(backends[PRUNED], [_image("img-gone", ALPHA_AXIS)])
        agents = {t: _agent(vespa, t) for t in (WRITER, READER)}
        _wait_until_ranked(agents[WRITER], ALPHA_AXIS, ["img-before"])
        _wait_until_ranked(agents[READER], BETA_AXIS, ["img-r-beta", "img-r-alpha"])
        pid_before = _proton_pid(container)

        # The registry's deployment lease is a document write, refused once the
        # block lands, so the blocking package is posted without it: the live
        # metadata and tenant schemas, built with the lowered limit.
        tenant_schemas = vespa_schema_manager.VespaSchemaManager(
            backend_endpoint="http://localhost",
            backend_port=config_port,
            schema_registry=backends[WRITER].schema_registry,
        )._get_existing_tenant_schemas()
        assert sorted(schema.name for schema in tenant_schemas) == sorted(
            schema_full_name(BASE_SCHEMA, t) for t in (WRITER, READER, PRUNED)
        )
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                vespa_schema_manager, "FEED_BLOCK_MEMORY_LIMIT", BLOCKING_LIMIT
            )
            vespa_schema_manager.VespaSchemaManager(
                backend_endpoint="http://localhost", backend_port=config_port
            )._deploy_package(
                lambda: _shared_vespa_application_package(
                    metadata_schemas() + tenant_schemas
                )
            )
        # Rewriting a stored document probes the block without adding one;
        # measured, the first refusal lands 1.1 s after the redeploy.
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            probe = backends[WRITER].ingest_documents(
                [_image("img-before", ALPHA_AXIS)], BASE_SCHEMA
            )
            if probe["failed_count"] == 1:
                break
            time.sleep(1)
        else:
            pytest.fail(f"feeding never blocked at limit {BLOCKING_LIMIT}: {probe}")

        yield {
            "vespa": vespa,
            "backends": backends,
            "agents": agents,
            "deployed_services": deployed_services,
            "deployed_limit": deployed_limit,
            "pid_before": pid_before,
        }
    finally:
        subprocess.run(["docker", "rm", "-f", container], capture_output=True)


def test_the_deployed_node_carries_the_memory_feed_block_limit(full_index):
    services = full_index["deployed_services"]
    limits = ElementTree.fromstring(services).find("content/tuning/resource-limits")

    assert [(limit.tag, limit.text) for limit in limits] == [
        ("disk", "0.90"),
        ("memory", "0.65"),
    ]
    assert services_tuning_current(services) is True
    assert full_index["deployed_limit"] == FEED_BLOCK_MEMORY_LIMIT == 0.65
    assert _effective_memory_limit(full_index["vespa"]["container_name"]) == (
        BLOCKING_LIMIT
    )


def test_each_refused_document_is_named_with_the_memory_limit(full_index):
    errors: list = []
    # Feeding embeds nothing: the model endpoint is never asked.
    generator = EmbeddingGeneratorImpl(
        {
            **shipped_profiles_config()["backend"]["profiles"][BASE_SCHEMA],
            "remote_inference_url": "http://127.0.0.1:9",
        },
        logging.getLogger(__name__),
        full_index["backends"][WRITER],
    )
    feeds = FeedBatches(generator._feed_documents, errors)
    for doc_id in REFUSED_IDS:
        feeds.add(_image(doc_id, BETA_AXIS))
    feeds.flush()

    assert feeds.fed == 0
    assert [(e["segment_id"], e["error_type"]) for e in errors] == [
        (doc_id, "FeedRejected") for doc_id in REFUSED_IDS
    ]
    assert [bool(_refusal(e["segment_id"]).fullmatch(e["error"])) for e in errors] == [
        True,
        True,
        True,
    ], [e["error"] for e in errors]
    assert stored_document_ids(
        full_index["vespa"]["http_port"], schema_full_name(BASE_SCHEMA, WRITER)
    ) == {"img-before"}


def test_every_tenant_is_searched_while_feeding_is_blocked(full_index):
    agents = full_index["agents"]
    plans = [(WRITER, ALPHA_AXIS), (READER, BETA_AXIS)] * 4
    barrier = threading.Barrier(len(plans))
    answers: dict[int, list[str]] = {}

    def search(slot: int, tenant: str, axis: int) -> None:
        barrier.wait(timeout=30)
        answers[slot] = _ranked(agents[tenant], axis)

    threads = [
        threading.Thread(target=search, args=(slot, tenant, axis))
        for slot, (tenant, axis) in enumerate(plans)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert answers == {
        slot: ["img-before"] if tenant == WRITER else ["img-r-beta", "img-r-alpha"]
        for slot, (tenant, _) in enumerate(plans)
    }


def test_the_search_process_keeps_running_through_refused_feeds(full_index):
    vespa = full_index["vespa"]
    full_index["backends"][WRITER].ingest_documents(
        [_image(f"burst{n}", BETA_AXIS) for n in range(20)], BASE_SCHEMA
    )

    assert _proton_pid(vespa["container_name"]) == full_index["pid_before"]
    # The Vespa pod's probes read the config server's health; the runtime's
    # readiness reads the container's application status.
    pod_probe = requests.get(
        f"http://localhost:{vespa['config_port']}/state/v1/health", timeout=10
    ).json()
    assert pod_probe["status"]["code"] == "up"
    assert asyncio.run(
        _backend_reachable(f"http://localhost:{vespa['http_port']}")
    ) == (True, "")
    assert _ranked(full_index["agents"][WRITER], ALPHA_AXIS) == ["img-before"]


def test_a_stored_item_is_deleted_while_feeding_is_blocked(full_index):
    """Deleting stored items is how a full index makes room again."""
    vespa = full_index["vespa"]
    schema = schema_full_name(BASE_SCHEMA, PRUNED)
    assert stored_document_ids(vespa["http_port"], schema) == {"img-gone"}

    deleted = full_index["backends"][PRUNED].delete_item_documents(
        BASE_SCHEMA, "img-gone"
    )

    assert deleted == 1
    assert stored_document_ids(vespa["http_port"], schema) == set()
