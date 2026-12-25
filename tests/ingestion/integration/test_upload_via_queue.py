"""End-to-end integration test for ``POST /ingestion/upload``.

Real services, real data, tight output assertions:
  - Real Redis 7.4 container (the queue + idempotency + status streams).
  - Real MinIO container (the s3:// object store the upload writes to).
  - Real Vespa container with the video profile schema deployed via the
    same ``ApplicationPackage`` path the production runtime uses.
  - Real worker running ``_default_processor`` so the actual
    ``VideoIngestionPipeline`` runs against a 61-second video constructed by
    repeating a tracked real-world MP4.

Asserts on the OUTPUT, not just structural shape:
  - HTTP response: exact source, identifiers, and three 30-second chunks.
  - MinIO: head_object confirms the bytes landed at the expected key.
  - Vespa: documents present at the expected schema, count matches
    chunks_created.
  - Status stream: ordered events queued → running → complete with
    matching ingest_id.
  - Idempotency: re-submit hits the done set, no new Vespa documents.

Profile choice: ``video_embeddinggemma2_sv_chunk_30s``, the shipped default
video profile, sends each chunk's frames to the EmbeddingGemma 2
(``vllm_omni_embed``) service, its description request to ``vllm_llm_student`` and
the real audio track to the exact ASR service; no model loads inside the
ingestion worker. Each 30-second chunk is stored as its own document.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import platform
import re
import socket
import subprocess
import tempfile
import time
from functools import partial
from pathlib import Path

import httpx
import pytest
import pytest_asyncio
import requests
from fastapi import FastAPI

from cogniverse_agents.graph.graph_schema import normalize_name
from tests.system.minio_test_manager import chart_minio_server_image
from tests.utils.docker_utils import start_docker_container_with_port_retry
from tests.utils.vllm_sidecar import OWNER_LABEL

TENANT_ID = "test_upload_queue"
PROFILE = "video_embeddinggemma2_sv_chunk_30s"
SOURCE_VIDEO_PATH = Path("tests/system/resources/videos/v_-D1gdv_gQyw.mp4")
SCHEMAS_DIR = Path(__file__).resolve().parents[3] / "configs" / "schemas"
UPLOAD_FILENAME = "repeated-real-video.mp4"
EXPECTED_CHUNKS = 3

REDIS_CONTAINER = "redis-upload-real-stack"
MINIO_CONTAINER = "minio-upload-real-stack"


def _set_test_vespa_disk_limit(app_package) -> None:
    """Let the isolated Vespa container write on a nearly full CI host."""
    from vespa.configuration.services import disk, resource_limits, services, tuning
    from vespa.package import ServicesConfiguration

    services_config = ServicesConfiguration(
        application_name=app_package.name,
        schemas=app_package.schemas,
        configurations=app_package.configurations or [],
        stateless_model_evaluation=app_package.stateless_model_evaluation,
        components=app_package.components or [],
        auth_clients=app_package.auth_clients or [],
        clusters=app_package.clusters or [],
    )
    root = services_config.services_config
    children = [
        child + tuning(resource_limits(disk("0.95")))
        if child.tag == "content"
        else child
        for child in root.children
    ]
    services_config.services_config = services(*children, **root.attrs)
    app_package.services_config = services_config


def _with_test_vespa_disk_limit(build_package):
    """The zero-argument package builder ``VespaSchemaManager._deploy_package``
    takes, with the disk limit set on every package it builds."""

    def build():
        app_package = build_package()
        _set_test_vespa_disk_limit(app_package)
        return app_package

    return build


def _install_test_vespa_disk_limit(monkeypatch) -> None:
    from cogniverse_vespa.backend import VespaBackend
    from cogniverse_vespa.vespa_schema_manager import VespaSchemaManager

    original_backend_deploy = VespaBackend._deploy_package
    original_manager_deploy = VespaSchemaManager._deploy_package

    def backend_deploy(self, app_package, *args, **kwargs):
        _set_test_vespa_disk_limit(app_package)
        return original_backend_deploy(self, app_package, *args, **kwargs)

    def manager_deploy(self, build_package, *args, **kwargs):
        return original_manager_deploy(
            self, _with_test_vespa_disk_limit(build_package), *args, **kwargs
        )

    monkeypatch.setattr(VespaBackend, "_deploy_package", backend_deploy)
    monkeypatch.setattr(VespaSchemaManager, "_deploy_package", manager_deploy)


def test_test_owned_vespa_package_raises_disk_write_limit():
    from vespa.package import ApplicationPackage

    from cogniverse_vespa.metadata_schemas import create_tenant_metadata_schema

    app_package = ApplicationPackage(
        name="cogniverse", schema=[create_tenant_metadata_schema()]
    )

    _set_test_vespa_disk_limit(app_package)

    services_xml = app_package.services_to_text
    assert (
        "<tuning>\n      <resource-limits>\n        <disk>0.95</disk>\n"
        "      </resource-limits>\n    </tuning>"
    ) in services_xml
    assert '<document type="tenant_metadata" mode="index">' in services_xml


def test_the_schema_manager_deploy_builds_packages_with_the_disk_write_limit():
    """The schema manager deploys from a package builder (schema drops on a
    tenant delete); every package the wrapped builder returns carries the
    limit."""
    from vespa.package import ApplicationPackage

    from cogniverse_vespa.metadata_schemas import create_tenant_metadata_schema

    built = []

    def build_package():
        built.append(
            ApplicationPackage(
                name="cogniverse", schema=[create_tenant_metadata_schema()]
            )
        )
        return built[-1]

    build = _with_test_vespa_disk_limit(build_package)
    packages = [build(), build()]

    assert packages == built
    disk_limit = (
        "<tuning>\n      <resource-limits>\n        <disk>0.95</disk>\n"
        "      </resource-limits>\n    </tuning>"
    )
    assert [disk_limit in package.services_to_text for package in packages] == [
        True,
        True,
    ]


@pytest.fixture(scope="module")
def upload_video_path(tmp_path_factory) -> Path:
    if not SOURCE_VIDEO_PATH.exists():
        pytest.fail(f"Tracked source video missing at {SOURCE_VIDEO_PATH}")
    output_path = tmp_path_factory.mktemp("upload-real-video") / UPLOAD_FILENAME
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-stream_loop",
                "-1",
                "-i",
                str(SOURCE_VIDEO_PATH),
                "-t",
                "61",
                "-map",
                "0:v:0",
                "-map",
                "0:a?",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-y",
                str(output_path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=codec_type,duration,nb_frames",
                "-of",
                "json",
                str(output_path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        pytest.fail(f"Could not construct 61-second real video fixture: {exc}")
    media = json.loads(probe.stdout)
    duration = float(media["format"]["duration"])
    assert 60.5 <= duration <= 61.5
    video_streams = [
        stream for stream in media["streams"] if stream["codec_type"] == "video"
    ]
    audio_streams = [
        stream for stream in media["streams"] if stream["codec_type"] == "audio"
    ]
    assert len(video_streams) == 1
    assert 60.5 <= float(video_streams[0]["duration"]) <= 61.5
    assert int(video_streams[0]["nb_frames"]) >= 1800
    assert len(audio_streams) == 1
    assert 60.5 <= float(audio_streams[0]["duration"]) <= 61.5
    assert output_path.stat().st_size > SOURCE_VIDEO_PATH.stat().st_size
    return output_path


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _docker_platform() -> str:
    machine = platform.machine().lower()
    return "linux/arm64" if machine in ("arm64", "aarch64") else "linux/amd64"


@pytest_asyncio.fixture
async def process_task_events(redis_container, monkeypatch):
    """The ingestion router's task event store, as main.py wires it: the
    store a submit lists its queued job in."""
    import redis.asyncio as aioredis

    from cogniverse_runtime.routers import ingestion as ingestion_router
    from cogniverse_runtime.task_events import TaskEventStore

    client = aioredis.from_url(redis_container, decode_responses=True)
    store = TaskEventStore(client)
    monkeypatch.setattr(ingestion_router, "_task_event_store", store)
    yield store
    await client.aclose()


@pytest.fixture(scope="module")
def redis_container():
    port = _free_port()
    subprocess.run(["docker", "rm", "-f", REDIS_CONTAINER], capture_output=True)
    result = subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            REDIS_CONTAINER,
            "--label",
            f"cogniverse-test-owner-pid={os.getpid()}",
            "-p",
            f"{port}:6379",
            "--platform",
            _docker_platform(),
            "redis:7.4-alpine",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        pytest.fail(f"Failed to start Redis: {result.stderr}")

    deadline = time.time() + 30
    while time.time() < deadline:
        ping = subprocess.run(
            ["docker", "exec", REDIS_CONTAINER, "redis-cli", "ping"],
            capture_output=True,
            text=True,
        )
        if ping.stdout.strip() == "PONG":
            break
        time.sleep(0.5)
    else:
        subprocess.run(["docker", "rm", "-f", REDIS_CONTAINER], capture_output=True)
        pytest.fail("Redis did not become ready within 30s")

    try:
        yield f"redis://127.0.0.1:{port}/0"
    finally:
        subprocess.run(["docker", "rm", "-f", REDIS_CONTAINER], capture_output=True)


@pytest.fixture(scope="module")
def minio_container():
    api_port = _free_port()
    console_port = _free_port()
    access_key = "test-access-key"
    secret_key = "test-secret-key-12chars"
    bucket = "test-ingest-real-stack"

    subprocess.run(["docker", "rm", "-f", MINIO_CONTAINER], capture_output=True)
    result = subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            MINIO_CONTAINER,
            "--label",
            f"cogniverse-test-owner-pid={os.getpid()}",
            "-p",
            f"{api_port}:9000",
            "-p",
            f"{console_port}:9001",
            "-e",
            f"MINIO_ROOT_USER={access_key}",
            "-e",
            f"MINIO_ROOT_PASSWORD={secret_key}",
            "--platform",
            _docker_platform(),
            chart_minio_server_image(),
            "server",
            "/data",
            "--console-address",
            ":9001",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        pytest.fail(f"Failed to start MinIO: {result.stderr}")

    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            r = requests.get(
                f"http://127.0.0.1:{api_port}/minio/health/ready", timeout=2
            )
            if r.status_code == 200:
                break
        except Exception:
            pass
        time.sleep(0.5)
    else:
        subprocess.run(["docker", "rm", "-f", MINIO_CONTAINER], capture_output=True)
        pytest.fail("MinIO did not become ready within 30s")

    # Create the bucket via boto3 — same client the upload helper uses.
    import boto3
    from botocore.client import Config

    s3 = boto3.client(
        "s3",
        endpoint_url=f"http://127.0.0.1:{api_port}",
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=Config(signature_version="s3v4"),
        region_name="us-east-1",
    )
    s3.create_bucket(Bucket=bucket)

    try:
        yield {
            "endpoint": f"http://127.0.0.1:{api_port}",
            "access_key": access_key,
            "secret_key": secret_key,
            "bucket": bucket,
        }
    finally:
        subprocess.run(["docker", "rm", "-f", MINIO_CONTAINER], capture_output=True)


def _wait_for_config_port(config_port: int, timeout: int = 180) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(
                f"http://localhost:{config_port}/ApplicationStatus", timeout=2
            )
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(1)
    return False


def _wait_for_data_port(http_port: int, timeout: int = 180) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(
                f"http://localhost:{http_port}/ApplicationStatus", timeout=5
            )
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(1)
    return False


def _wait_for_schema_ready(
    http_port: int, schema_name: str, timeout: int = 120
) -> bool:
    """Confirm the schema accepts writes by GETting any docid (404 is fine —
    proves the dispatcher knows the schema). Pre-deploy returns 400."""
    deadline = time.time() + timeout
    url = (
        f"http://localhost:{http_port}/document/v1/{schema_name}/"
        f"{schema_name}/docid/_probe"
    )
    while time.time() < deadline:
        try:
            r = requests.get(url, timeout=5)
            if r.status_code in (200, 404):
                return True
        except Exception:
            pass
        time.sleep(1)
    return False


def _deploy_metadata_schemas(config_port: int) -> None:
    """Deploy ONLY the four Vespa metadata schemas. The video profile
    schema is deployed by the worker's SchemaRegistry on first ingest,
    tenant-scoped — pre-deploying it here would put a non-tenant base
    schema in Vespa that the registry doesn't know about, and the
    backend's deploy_schemas safety check refuses to overwrite unknown
    schemas (correct behaviour: refuses silent dropping)."""
    from vespa.package import ApplicationPackage

    from cogniverse_vespa.metadata_schemas import (
        create_adapter_registry_schema,
        create_config_metadata_schema,
        create_organization_metadata_schema,
        create_tenant_metadata_schema,
    )
    from cogniverse_vespa.vespa_schema_manager import VespaSchemaManager

    metadata_schemas = [
        create_organization_metadata_schema(),
        create_tenant_metadata_schema(),
        create_config_metadata_schema(),
        create_adapter_registry_schema(),
    ]
    app_package = ApplicationPackage(name="cogniverse", schema=metadata_schemas)
    _set_test_vespa_disk_limit(app_package)
    mgr = VespaSchemaManager(
        backend_endpoint="http://localhost", backend_port=config_port
    )
    mgr._deploy_package(lambda: app_package)


@pytest.fixture(scope="module")
def vespa_backend():
    """Real Vespa with the video profile schema deployed via the same
    ApplicationPackage path the production runtime uses."""
    # The runtime computes config_port from http_port via
    # `calculate_config_port`, which assumes the standard 19071-8080=10991
    # offset; the allocator keeps it, so the worker's deploy URL matches the
    # container's actual config port.
    vespa_container, http_port, config_port = start_docker_container_with_port_retry(
        __name__,
        name_prefix="vespa-upload-real-stack",
        image="vespaengine/vespa:8.668.5",
        container_ports=(8080, 19071),
        extra_run_args=[
            "--label",
            f"{OWNER_LABEL}={os.getpid()}",
            "--platform",
            _docker_platform(),
        ],
    )

    if not _wait_for_config_port(config_port):
        subprocess.run(["docker", "rm", "-f", vespa_container], capture_output=True)
        pytest.fail("Vespa config port not ready within 180s")

    time.sleep(10)

    try:
        _deploy_metadata_schemas(config_port)
    except Exception as exc:
        subprocess.run(["docker", "rm", "-f", vespa_container], capture_output=True)
        pytest.fail(f"Metadata schema deploy failed: {exc}")

    if not _wait_for_data_port(http_port):
        subprocess.run(["docker", "rm", "-f", vespa_container], capture_output=True)
        pytest.fail("Vespa data port not ready within 180s after deploy")

    # Wait for one of the metadata schemas to be ready — confirms Vespa
    # has converged. The video profile schema is deployed lazily by the
    # worker on first ingest.
    if not _wait_for_schema_ready(http_port, "tenant_metadata"):
        subprocess.run(["docker", "rm", "-f", vespa_container], capture_output=True)
        pytest.fail("tenant_metadata schema not ready within 120s")

    try:
        yield {"http_port": http_port, "config_port": config_port}
    finally:
        subprocess.run(["docker", "rm", "-f", vespa_container], capture_output=True)


@pytest_asyncio.fixture
async def claim_lm_required(request):
    return getattr(request, "param", True)


@pytest_asyncio.fixture
async def real_stack(
    redis_container,
    minio_container,
    vespa_backend,
    inference_endpoints,
    phoenix_container,
    monkeypatch,
    claim_lm_required,
):
    """All env vars the runtime + worker need, plus a Redis client + S3
    client the test can use directly for output assertions.

    ``phoenix_container`` provides the collector this stack's telemetry
    targets (it sets ``TELEMETRY_OTLP_ENDPOINT`` and resets the manager
    singleton) — without it the worker's spans export to the default
    localhost:4317 and every run ends in connection failures."""
    _install_test_vespa_disk_limit(monkeypatch)

    # Earlier modules in the same session leave BackendRegistry singletons
    # bound to their (now-dead) containers; a stale shared SchemaRegistry
    # makes the worker's auto-deploy silently target the wrong Vespa and
    # every feed 599s with "Document type does not exist".
    from cogniverse_core.registries.backend_registry import BackendRegistry

    BackendRegistry._instance = None
    BackendRegistry._backend_instances.clear()
    BackendRegistry._shared_schema_registry = None

    monkeypatch.setenv("REDIS_URL", redis_container)
    monkeypatch.setenv("INGEST_QUEUE_DEPTH_LIMIT", "100")
    monkeypatch.setenv("INGEST_PER_TENANT_CONCURRENCY", "5")
    # Long enough that a done-record survives the slow CPU pipeline (~100s+
    # per job) until the idempotency re-submit checks it.
    monkeypatch.setenv("INGEST_IDEMPOTENCY_TTL_SECONDS", "3600")
    monkeypatch.setenv("MINIO_ENDPOINT", minio_container["endpoint"])
    monkeypatch.setenv("MINIO_ACCESS_KEY", minio_container["access_key"])
    monkeypatch.setenv("MINIO_SECRET_KEY", minio_container["secret_key"])
    monkeypatch.setenv("MINIO_DEFAULT_BUCKET", minio_container["bucket"])
    # The worker entrypoint maps MINIO_* onto AWS_* for botocore
    # (configure_runtime_library_defaults); the in-process worker bypasses
    # main(), so the media locator's s3fs download needs the mapping here.
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", minio_container["access_key"])
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", minio_container["secret_key"])
    monkeypatch.setenv("BACKEND_URL", "http://localhost")
    monkeypatch.setenv("BACKEND_PORT", str(vespa_backend["http_port"]))

    # ConfigUtils._ensure_backend_config merges the JSON file's backend
    # block over the per-tenant config, but treats `http://localhost`/8080
    # as "no override" — so even with BACKEND_PORT set, the runtime
    # picks up the JSON file's hard-coded port 8080 and silently routes
    # to whatever runs on host port 8080 (e.g., a local k3d cluster).
    # Patch the JSON config to point at this test's Vespa.
    src_config_path = Path("configs/config.json")
    config_blob = json.loads(src_config_path.read_text())
    config_blob["backend"]["port"] = vespa_backend["http_port"]
    config_blob["backend"]["url"] = "http://localhost"
    config_blob["active_video_profile"] = PROFILE
    config_blob["backend"]["default_profiles"]["video"]["profile"] = PROFILE
    # The worker resolves llm_config.primary from this config for KG
    # entity/claim extraction; the repo blob's api_base names an endpoint
    # this stack does not own. ensure_llm probes the configured endpoints
    # for the exact model and provisions the test sidecar when none is
    # live, so the seeded endpoint is serving at seed time.
    from tests.utils.hermetic_llm import MODEL, ensure_llm

    config_blob["llm_config"]["primary"]["api_base"] = (
        ensure_llm(model=MODEL) if claim_lm_required else "http://127.0.0.1:1/v1"
    )
    test_config_dir = Path(tempfile.mkdtemp(prefix="upload-queue-config-"))
    (test_config_dir / "schemas").mkdir(parents=True, exist_ok=True)
    # ConfigUtils' tenant-merge needs the schemas dir at the same level
    # as config.json, so symlink the real one in.
    real_schemas_dir = (src_config_path.parent / "schemas").resolve()
    schemas_link = test_config_dir / "schemas"
    if schemas_link.exists():
        schemas_link.rmdir()
    schemas_link.symlink_to(real_schemas_dir, target_is_directory=True)
    test_config_path = test_config_dir / "config.json"
    test_config_path.write_text(json.dumps(config_blob))
    monkeypatch.setenv("COGNIVERSE_CONFIG", str(test_config_path))

    # The entrypoint injects the OTLP endpoint into the manager singleton
    # (main.py get_telemetry_manager(..., otlp_endpoint=...)); the in-process
    # worker bypasses main(), so prime the singleton the same way or its spans
    # export to the default localhost:4317 instead of this stack's Phoenix.
    from cogniverse_foundation.telemetry.manager import (
        TelemetryManager,
        get_telemetry_manager,
    )

    TelemetryManager.reset()
    get_telemetry_manager(otlp_endpoint=os.environ["TELEMETRY_OTLP_ENDPOINT"])

    # Seed SystemConfig in the test Vespa so ConfigManager.get_system_config
    # returns the right backend_port instead of falling back to SystemConfig()
    # defaults (which would also point at 8080).
    from cogniverse_foundation.config.unified_config import SystemConfig
    from cogniverse_foundation.config.utils import create_default_config_manager

    seed_cm = create_default_config_manager()
    seed_cm.set_system_config(
        SystemConfig(
            backend_url="http://localhost",
            backend_port=vespa_backend["http_port"],
            # The /ingestion/upload route reads these off SystemConfig (not env)
            # for its deploy-gate; point them at the real test containers.
            redis_url=redis_container,
            minio_endpoint=minio_container["endpoint"],
            # The claim extractor loads the tenant's compiled artifact from
            # the dataset store at these endpoints; they must be this test's
            # Phoenix, not SystemConfig's localhost:6006 default.
            telemetry_url=phoenix_container["http_endpoint"],
            telemetry_collector_endpoint=phoenix_container["otlp_endpoint"],
            # The embedding factory and the worker's GraphManager factory
            # both resolve endpoints from this dict (vllm_omni_embed at
            # embedding-generator build time and for graph nodes; gliner at
            # graph extraction). Seed every endpoint this test declared so
            # KG-enabled profiles reach the real sidecars.
            inference_service_urls={
                service: endpoint.base_url
                for service, endpoint in inference_endpoints.items()
            },
        )
    )

    from cogniverse_core.redis_client import close_redis, get_redis

    await close_redis()
    redis = await get_redis(redis_container)
    await redis.flushdb()

    import boto3
    from botocore.client import Config

    s3 = boto3.client(
        "s3",
        endpoint_url=minio_container["endpoint"],
        aws_access_key_id=minio_container["access_key"],
        aws_secret_access_key=minio_container["secret_key"],
        config=Config(signature_version="s3v4"),
        region_name="us-east-1",
    )

    yield {
        "redis": redis,
        "s3": s3,
        "bucket": minio_container["bucket"],
        "vespa_http_port": vespa_backend["http_port"],
        "phoenix_http_endpoint": phoenix_container["http_endpoint"],
    }
    await close_redis()
    TelemetryManager.reset()


@pytest_asyncio.fixture
async def worker_task(real_stack):
    """Real worker spawned in-process. Uses ``_default_processor`` so
    the actual ``VideoIngestionPipeline`` runs."""
    from cogniverse_core.redis_client import get_redis
    from cogniverse_runtime.ingestion_worker.worker import (
        WorkerConfig,
        _claim_loop,
        _default_processor,
        _mark_graph_pending,
        _media_config_from_defaults,
    )

    stop = asyncio.Event()
    config = WorkerConfig()
    config.claim_block_ms = 200
    redis = await get_redis(os.environ["REDIS_URL"])
    claimed_jobs = []

    async def _recording_processor(job):
        claimed_jobs.append(job)
        return await _default_processor(
            job,
            service_urls=config.inference_service_urls,
            mark_graph_pending=partial(_mark_graph_pending, redis),
            graph_deadline_s=config.graph_deadline_s,
            schemas_dir=SCHEMAS_DIR,
            media_config=_media_config_from_defaults(
                {"minio_endpoint": os.environ["MINIO_ENDPOINT"]}
            ),
        )

    task = asyncio.create_task(
        _claim_loop(
            redis,
            config,
            stop,
            processor=_recording_processor,
        )
    )
    yield {"task": task, "claimed_jobs": claimed_jobs}
    stop.set()
    try:
        await asyncio.wait_for(task, timeout=5)
    except asyncio.TimeoutError:
        task.cancel()


@pytest.fixture(scope="module")
def _tenant_registration_cleanup(vespa_backend):
    """Delete the org/tenant registration docs ``create_tenant`` wrote.

    ``http_client`` registers the ``test_upload_queue`` tenant (which
    auto-creates its org) in the tenant-manager's metadata store, which the
    registry resolves against this module's Vespa. The registration would
    show up in any later suite that enumerates all registered tenants, so
    the two metadata docs are deleted after the module's tests. Depends on
    ``vespa_backend`` so this teardown runs while that container is still
    up, and drops the tenant-manager config manager so later suites resolve
    their own backend.
    """
    yield
    from cogniverse_runtime.admin import tenant_manager

    backend = tenant_manager.get_backend()
    tenant_manager.set_config_manager(None)
    canonical_tenant = f"{TENANT_ID}:{TENANT_ID}"
    for schema, doc_id in (
        ("tenant_metadata", canonical_tenant),
        ("organization_metadata", TENANT_ID),
    ):
        try:
            backend.delete_metadata_document(schema=schema, doc_id=doc_id)
        except Exception:
            pass


@pytest.fixture
def upload_config_manager(real_stack):
    from cogniverse_foundation.config.manager import ConfigManager
    from cogniverse_foundation.config.utils import create_default_config_manager
    from cogniverse_sdk.interfaces.config_store import ConfigScope

    manager = ConfigManager(
        store=create_default_config_manager().store,
        scoped_config_refresh_s=0,
        scoped_config_max_staleness_s=0,
    )
    coordinates = {
        "tenant_id": f"{TENANT_ID}:{TENANT_ID}",
        "scope": ConfigScope.BACKEND,
        "service": "backend",
        "config_key": "backend_config",
    }
    before = manager.store.get_config(**coordinates)
    yield manager
    if before is None:
        manager.store.delete_config(**coordinates)
    else:
        manager.store.set_config(**coordinates, config_value=before.config_value)


@pytest.mark.parametrize("prior", [None, {"sentinel": "pre-test backend"}])
def test_upload_config_manager_restores_the_tenant_backend_config(
    vespa_backend, monkeypatch, prior
):
    """The fixture's teardown puts back the tenant backend_config it found and
    removes only one it did not find."""
    from cogniverse_foundation.config.utils import create_default_config_manager
    from cogniverse_sdk.interfaces.config_store import ConfigScope

    monkeypatch.setenv("BACKEND_URL", "http://localhost")
    monkeypatch.setenv("BACKEND_PORT", str(vespa_backend["http_port"]))

    coordinates = {
        "tenant_id": f"{TENANT_ID}:{TENANT_ID}",
        "scope": ConfigScope.BACKEND,
        "service": "backend",
        "config_key": "backend_config",
    }
    store = create_default_config_manager().store
    found = store.get_config(**coordinates)
    store.delete_config(**coordinates)
    if prior is not None:
        store.set_config(**coordinates, config_value=prior)
    try:
        fixture = upload_config_manager.__wrapped__(real_stack=None)
        manager = next(fixture)
        manager.store.set_config(
            **coordinates, config_value={"sentinel": "written by the test"}
        )
        with pytest.raises(StopIteration):
            next(fixture)

        restored = store.get_config(**coordinates)
        if prior is None:
            assert restored is None
        else:
            assert restored.config_value == prior
    finally:
        if found is None:
            store.delete_config(**coordinates)
        else:
            store.set_config(**coordinates, config_value=found.config_value)


@pytest_asyncio.fixture
async def http_client(
    real_stack, _tenant_registration_cleanup, upload_config_manager, process_task_events
):
    """FastAPI ASGI client mounting the real ingestion router + status_api."""
    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
    from cogniverse_runtime.ingestion_worker import status_api as ingest_status
    from cogniverse_runtime.routers import ingestion as ingestion_router

    application = FastAPI()
    application.include_router(ingestion_router.router, prefix="/ingestion")
    application.include_router(ingest_status.router, prefix="/ingestion")

    # The router's ConfigManager / SchemaLoader dependencies 503 until
    # overridden — wire them as main.py does so the upload route is reachable
    # (real_stack already seeded SystemConfig in the test Vespa).
    config_manager = upload_config_manager
    schema_loader = FilesystemSchemaLoader(Path("configs/schemas"))
    application.dependency_overrides[ingestion_router.get_config_manager_dependency] = (
        lambda: config_manager
    )
    application.dependency_overrides[ingestion_router.get_schema_loader_dependency] = (
        lambda: schema_loader
    )

    # The upload route calls assert_tenant_exists, which reads tenant_metadata
    # via the tenant manager — wire it and ensure the tenant exists so the
    # route doesn't 404 before the MinIO/Redis env checks.
    from fastapi import HTTPException

    from cogniverse_runtime.admin import tenant_manager
    from cogniverse_runtime.admin.models import CreateTenantRequest

    tenant_manager.set_config_manager(config_manager)
    tenant_manager.set_schema_loader(schema_loader)
    try:
        await tenant_manager.create_tenant(
            CreateTenantRequest(tenant_id=TENANT_ID, created_by="test")
        )
    except HTTPException as exc:
        if exc.status_code != 409:  # 409 = already exists (module-scoped reuse)
            raise

    transport = httpx.ASGITransport(app=application)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test", timeout=900
    ) as c:
        yield c


def _vespa_visit_count(
    http_port: int,
    base_schema_name: str,
    tenant_id: str,
    wait_seconds: int = 60,
) -> int:
    """Count documents the worker fed for ``tenant_id`` under ``base_schema_name``.

    The worker deploys schema as ``<base>_<canonical_tenant>`` (the deploy
    path canonicalizes ``tenant`` → ``tenant:tenant`` → ``tenant_tenant``), so
    the visit URL must use that canonical tenant-scoped name.

    Polls up to ``wait_seconds`` because content/distributor nodes lag
    config-server schema activation by 30-120s on a fresh container —
    feed acks before docs are queryable. Returns the first non-zero count
    or 0 after the deadline."""
    from cogniverse_core.common.tenant_utils import canonical_tenant_id

    canonical_suffix = canonical_tenant_id(tenant_id).replace(":", "_")
    schema_name = f"{base_schema_name}_{canonical_suffix}"
    yql = f"select * from {schema_name} where true"
    deadline = time.time() + wait_seconds
    last_status = None
    last_text = None
    while time.time() < deadline:
        try:
            r = requests.get(
                f"http://localhost:{http_port}/search/",
                params={"yql": yql, "hits": 100},
                timeout=15,
            )
            last_status = r.status_code
            last_text = r.text[:1500]
            if r.ok:
                body = r.json()
                total = body.get("root", {}).get("fields", {}).get("totalCount", 0)
                if total:
                    return total
        except Exception as exc:
            last_status = f"exc:{exc}"
        time.sleep(2)

    raise AssertionError(
        f"Vespa /search returned 0 hits for {schema_name} after {wait_seconds}s. "
        f"last_status={last_status} body={last_text}"
    )


def _vespa_source_urls(http_port: int, base_schema_name: str, tenant_id: str) -> set:
    """Return the distinct ``source_url`` field values on the fed documents.

    The worker localizes the uploaded ``s3://`` object to a temp file before
    processing; every indexed document must still record the canonical
    ``s3://`` source_url (not the ``file://`` temp path) so answer-time keyframe
    resolution can derive the object-store bucket from a hit's own source_url.
    """
    from cogniverse_core.common.tenant_utils import canonical_tenant_id

    canonical_suffix = canonical_tenant_id(tenant_id).replace(":", "_")
    schema_name = f"{base_schema_name}_{canonical_suffix}"
    yql = f"select source_url from {schema_name} where true"
    r = requests.get(
        f"http://localhost:{http_port}/search/",
        params={"yql": yql, "hits": 100},
        timeout=15,
    )
    r.raise_for_status()
    children = r.json().get("root", {}).get("children", []) or []
    return {
        (c.get("fields") or {}).get("source_url")
        for c in children
        if (c.get("fields") or {}).get("source_url")
    }


def _vespa_document_ids(
    http_port: int,
    base_schema_name: str,
    tenant_id: str,
    wait_seconds: int = 60,
) -> set[str]:
    """Return the exact application document ids persisted for an upload."""
    from cogniverse_core.common.tenant_utils import canonical_tenant_id

    canonical_suffix = canonical_tenant_id(tenant_id).replace(":", "_")
    schema_name = f"{base_schema_name}_{canonical_suffix}"
    yql = f"select * from {schema_name} where true"
    deadline = time.monotonic() + wait_seconds
    document_ids: set[str] = set()
    while time.monotonic() < deadline:
        response = requests.get(
            f"http://localhost:{http_port}/search/",
            params={"yql": yql, "hits": 100},
            timeout=15,
        )
        response.raise_for_status()
        document_ids = {
            raw_id.split("::", 1)[1]
            for child in response.json().get("root", {}).get("children", []) or []
            if isinstance((raw_id := child.get("id")), str) and "::" in raw_id
        }
        if document_ids:
            return document_ids
        time.sleep(2)
    return document_ids


def _vespa_video_titles(
    http_port: int, base_schema_name: str, tenant_id: str, wait_seconds: int = 60
) -> set[str]:
    """Return the distinct video_title values for the tenant's video docs."""
    from cogniverse_core.common.tenant_utils import canonical_tenant_id

    canonical_suffix = canonical_tenant_id(tenant_id).replace(":", "_")
    schema_name = f"{base_schema_name}_{canonical_suffix}"
    yql = f"select video_title from {schema_name} where true"
    deadline = time.time() + wait_seconds
    titles: set[str] = set()
    while time.time() < deadline:
        try:
            r = requests.get(
                f"http://localhost:{http_port}/search/",
                params={"yql": yql, "hits": 100},
                timeout=15,
            )
            if r.ok:
                children = r.json().get("root", {}).get("children", []) or []
                titles = {
                    (c.get("fields") or {}).get("video_title")
                    for c in children
                    if (c.get("fields") or {}).get("video_title")
                }
                if titles:
                    return titles
        except Exception:
            pass
        time.sleep(2)
    return titles


def _vespa_graph_documents(
    http_port: int,
    tenant_id: str,
    expected_nodes: int,
    expected_edges: int,
    wait_seconds: int = 60,
) -> tuple:
    """Return the persisted knowledge-graph (node_docs, edge_docs) for the
    tenant. Polls until the counts reach the expected pair — feed acks
    before docs are queryable on a fresh container — then returns whatever
    is visible so the caller's equality asserts report the true state."""
    from cogniverse_core.common.tenant_utils import canonical_tenant_id

    canonical_suffix = canonical_tenant_id(tenant_id).replace(":", "_")
    schema_name = f"knowledge_graph_{canonical_suffix}"
    yql = f"select * from {schema_name} where true"
    deadline = time.time() + wait_seconds
    nodes: list = []
    edges: list = []
    while time.time() < deadline:
        try:
            r = requests.get(
                f"http://localhost:{http_port}/search/",
                params={"yql": yql, "hits": 400},
                timeout=15,
            )
            if r.ok:
                children = r.json().get("root", {}).get("children", []) or []
                fields = [c.get("fields") or {} for c in children]
                nodes = [f for f in fields if f.get("doc_type") == "node"]
                edges = [f for f in fields if f.get("doc_type") == "edge"]
                if len(nodes) == expected_nodes and len(edges) == expected_edges:
                    return nodes, edges
        except requests.RequestException:
            pass
        time.sleep(2)
    return nodes, edges


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_omitted_profile_crosses_real_minio_redis_and_worker(
    redis_container, minio_container, vespa_backend, monkeypatch, process_task_events
):
    """Concurrent tenant selections reach storage and claimed jobs unchanged."""
    import boto3
    from botocore.client import Config

    from cogniverse_core.redis_client import close_redis, get_redis
    from cogniverse_foundation.config.manager import ConfigManager
    from cogniverse_foundation.config.unified_config import BackendConfig, SystemConfig
    from cogniverse_runtime.ingestion_worker import queue
    from cogniverse_runtime.ingestion_worker.worker import WorkerConfig, _claim_loop
    from cogniverse_runtime.routers import ingestion as ingestion_router
    from cogniverse_vespa.config.config_store import VespaConfigStore

    tenant_profiles = {
        "boundary:alpha": PROFILE,
        "boundary:beta": "video_embeddinggemma2_sv_chunk_6s",
    }
    video_bytes = b"owned-real-minio-redis-worker-boundary"
    monkeypatch.setenv("REDIS_URL", redis_container)
    monkeypatch.setenv("MINIO_ENDPOINT", minio_container["endpoint"])
    monkeypatch.setenv("MINIO_ACCESS_KEY", minio_container["access_key"])
    monkeypatch.setenv("MINIO_SECRET_KEY", minio_container["secret_key"])
    monkeypatch.setenv("MINIO_DEFAULT_BUCKET", minio_container["bucket"])

    config_store = VespaConfigStore(
        backend_url="http://localhost",
        backend_port=vespa_backend["http_port"],
    )
    manager = ConfigManager(
        store=config_store,
        scoped_config_refresh_s=0,
        scoped_config_max_staleness_s=0,
    )
    manager.set_system_config(
        SystemConfig(
            search_backend="vespa",
            redis_url=redis_container,
            minio_endpoint=minio_container["endpoint"],
        )
    )
    for tenant, profile in tenant_profiles.items():
        manager.set_backend_config(
            BackendConfig(
                tenant_id=tenant,
                default_profiles={"video": {"profile": profile}},
            )
        )

    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        stored_defaults = {
            tenant: manager.get_backend_config(tenant).default_profiles
            for tenant in tenant_profiles
        }
        if stored_defaults == {
            tenant: {"video": {"profile": profile}}
            for tenant, profile in tenant_profiles.items()
        }:
            break
        await asyncio.sleep(0.2)
    else:
        pytest.fail("tenant default profile did not round-trip through Vespa")

    async def _tenant_exists(tenant_id: str) -> None:
        assert tenant_id in tenant_profiles

    monkeypatch.setattr(ingestion_router, "assert_tenant_exists", _tenant_exists)

    application = FastAPI()
    application.include_router(ingestion_router.router, prefix="/ingestion")
    application.dependency_overrides[ingestion_router.get_config_manager_dependency] = (
        lambda: manager
    )

    await close_redis()
    redis = await get_redis(redis_container)
    await redis.flushdb()
    s3 = boto3.client(
        "s3",
        endpoint_url=minio_container["endpoint"],
        aws_access_key_id=minio_container["access_key"],
        aws_secret_access_key=minio_container["secret_key"],
        config=Config(signature_version="s3v4"),
        region_name="us-east-1",
    )
    claimed_jobs = []

    async def _processor(job):
        claimed_jobs.append(job)
        return {
            "video_id": f"boundary-video-{job.tenant_id}",
            "documents_fed": 0,
            "graph_nodes": 0,
            "graph_edges": 0,
        }

    stop = asyncio.Event()
    worker_config = WorkerConfig()
    worker_config.claim_block_ms = 100
    worker = None
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=application),
            base_url="http://test",
        ) as client:
            requests_in_flight = [
                asyncio.create_task(
                    client.post(
                        "/ingestion/upload",
                        params={"wait": "true", "wait_timeout": 60},
                        files={"file": ("boundary.mp4", video_bytes, "video/mp4")},
                        data={"tenant_id": tenant},
                    )
                )
                for tenant in tenant_profiles
            ]
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                if await redis.xlen(queue.QUEUE_STREAM) == 2:
                    break
                await asyncio.sleep(0.05)
            else:
                pytest.fail("concurrent uploads did not both reach Redis")

            entries = await redis.xrange(queue.QUEUE_STREAM, min="-", max="+")
            assert {
                (fields["tenant_id"], fields["profile"])
                for _message_id, fields in entries
            } == set(tenant_profiles.items())

            worker = asyncio.create_task(
                _claim_loop(redis, worker_config, stop, processor=_processor)
            )
            responses = await asyncio.gather(*requests_in_flight)

        assert [response.status_code for response in responses] == [200, 200]
        bodies = [response.json() for response in responses]
        assert [body["state"] for body in bodies] == ["complete", "complete"]
        assert {(job.tenant_id, job.profile) for job in claimed_jobs} == set(
            tenant_profiles.items()
        )
        assert await redis.xlen(queue.QUEUE_STREAM) == 0

        for tenant, body in zip(tenant_profiles, bodies):
            assert body["video_id"] == f"boundary-video-{tenant}"
            key = body["source_url"].split(f"{minio_container['bucket']}/", 1)[1]
            assert key.startswith(f"{tenant}/")
            stored = s3.get_object(Bucket=minio_container["bucket"], Key=key)[
                "Body"
            ].read()
            assert stored == video_bytes
    finally:
        stop.set()
        if worker is not None:
            await asyncio.wait_for(worker, timeout=5)
        await close_redis()


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_profile_failures_leave_real_minio_and_redis_unchanged(
    redis_container, minio_container, vespa_backend, monkeypatch, process_task_events
):
    """Invalid input and a broken config response precede object/queue writes."""
    import boto3
    from botocore.client import Config

    from cogniverse_core.redis_client import close_redis, get_redis
    from cogniverse_foundation.config.manager import ConfigManager
    from cogniverse_foundation.config.unified_config import BackendConfig, SystemConfig
    from cogniverse_runtime.ingestion_worker import queue
    from cogniverse_runtime.routers import ingestion as ingestion_router
    from cogniverse_vespa.config.config_store import VespaConfigStore
    from tests.utils.http_fault_proxy import InterceptFaultProxy

    tenant = "boundary:failures"
    monkeypatch.setenv("REDIS_URL", redis_container)
    monkeypatch.setenv("MINIO_ENDPOINT", minio_container["endpoint"])
    monkeypatch.setenv("MINIO_ACCESS_KEY", minio_container["access_key"])
    monkeypatch.setenv("MINIO_SECRET_KEY", minio_container["secret_key"])
    monkeypatch.setenv("MINIO_DEFAULT_BUCKET", minio_container["bucket"])

    store = VespaConfigStore(
        backend_url="http://localhost", backend_port=vespa_backend["http_port"]
    )
    manager = ConfigManager(
        store=store, scoped_config_refresh_s=0, scoped_config_max_staleness_s=0
    )
    manager.set_system_config(
        SystemConfig(
            search_backend="vespa",
            redis_url=redis_container,
            minio_endpoint=minio_container["endpoint"],
        )
    )
    manager.set_backend_config(
        BackendConfig(
            tenant_id=tenant,
            default_profiles={"video": {"profile": PROFILE}},
        )
    )

    async def _tenant_exists(tenant_id: str) -> None:
        assert tenant_id == tenant

    monkeypatch.setattr(ingestion_router, "assert_tenant_exists", _tenant_exists)
    application = FastAPI()
    application.include_router(ingestion_router.router, prefix="/ingestion")
    application.dependency_overrides[ingestion_router.get_config_manager_dependency] = (
        lambda: manager
    )

    await close_redis()
    redis = await get_redis(redis_container)
    await redis.flushdb()
    s3 = boto3.client(
        "s3",
        endpoint_url=minio_container["endpoint"],
        aws_access_key_id=minio_container["access_key"],
        aws_secret_access_key=minio_container["secret_key"],
        config=Config(signature_version="s3v4"),
        region_name="us-east-1",
    )

    def object_inventory() -> dict[str, tuple[int, str]]:
        response = s3.list_objects_v2(Bucket=minio_container["bucket"])
        return {
            item["Key"]: (item["Size"], item["ETag"])
            for item in response.get("Contents", [])
        }

    objects_before = object_inventory()
    queue_before = await redis.xrange(queue.QUEUE_STREAM, min="-", max="+")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=application), base_url="http://test"
    ) as client:
        invalid = await client.post(
            "/ingestion/upload",
            files={"file": ("invalid.mp4", b"invalid-profile-bytes", "video/mp4")},
            data={"tenant_id": tenant, "profile": "missing-video-profile"},
        )

    assert invalid.status_code == 422
    assert invalid.json() == {
        "detail": "profile must name a configured profile with usable strategies"
    }
    assert object_inventory() == objects_before
    assert await redis.xrange(queue.QUEUE_STREAM, min="-", max="+") == queue_before

    def malformed_config_read(method: str, path: str, _body: bytes):
        if method == "GET" and path.startswith("/document/v1/config_metadata/"):
            return 200, {"documents": "not-a-list"}
        return None

    with InterceptFaultProxy(
        f"http://localhost:{vespa_backend['http_port']}", malformed_config_read
    ) as proxy:
        failing_store = VespaConfigStore(
            backend_url="http://127.0.0.1", backend_port=proxy.port
        )
        failing_manager = ConfigManager(
            store=failing_store,
            scoped_config_refresh_s=0,
            scoped_config_max_staleness_s=0,
        )
        application.dependency_overrides[
            ingestion_router.get_config_manager_dependency
        ] = lambda: failing_manager
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=application), base_url="http://test"
        ) as client:
            unavailable = await client.post(
                "/ingestion/upload",
                files={"file": ("config-down.mp4", b"config-down-bytes", "video/mp4")},
                data={"tenant_id": tenant},
            )
        failing_store.close()

    assert unavailable.status_code == 503
    assert unavailable.json() == {
        "detail": {
            "error": "upload_profile_unavailable",
            "message": (
                f"Upload profile configuration is unavailable for tenant "
                f"'{tenant}'; retry."
            ),
            "failure": "ConfigStoreUnavailableError",
            "tenant_id": tenant,
        }
    }
    assert object_inventory() == objects_before
    assert await redis.xrange(queue.QUEUE_STREAM, min="-", max="+") == queue_before
    await close_redis()
    store.close()


@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.asyncio
async def test_redis_failure_after_real_minio_upload_keeps_truthful_side_effects(
    redis_container, minio_container, vespa_backend, monkeypatch, process_task_events
):
    """A queue outage returns 503 after preserving the content-addressed object."""
    import boto3
    import redis.asyncio as aioredis
    from botocore.client import Config

    from cogniverse_core.redis_client import close_redis
    from cogniverse_foundation.config.manager import ConfigManager
    from cogniverse_foundation.config.unified_config import BackendConfig, SystemConfig
    from cogniverse_runtime.ingestion_worker import queue
    from cogniverse_runtime.routers import ingestion as ingestion_router
    from cogniverse_vespa.config.config_store import VespaConfigStore

    tenant = "boundary:redis-failure"
    video_bytes = b"redis-failure-after-real-object-upload"
    closed_redis_port = _free_port()
    closed_redis_url = f"redis://127.0.0.1:{closed_redis_port}/0"
    monkeypatch.setenv("MINIO_ENDPOINT", minio_container["endpoint"])
    monkeypatch.setenv("MINIO_ACCESS_KEY", minio_container["access_key"])
    monkeypatch.setenv("MINIO_SECRET_KEY", minio_container["secret_key"])
    monkeypatch.setenv("MINIO_DEFAULT_BUCKET", minio_container["bucket"])

    store = VespaConfigStore(
        backend_url="http://localhost", backend_port=vespa_backend["http_port"]
    )
    manager = ConfigManager(
        store=store, scoped_config_refresh_s=0, scoped_config_max_staleness_s=0
    )
    manager.set_system_config(
        SystemConfig(
            search_backend="vespa",
            redis_url=closed_redis_url,
            minio_endpoint=minio_container["endpoint"],
        )
    )
    manager.set_backend_config(
        BackendConfig(
            tenant_id=tenant,
            default_profiles={"video": {"profile": PROFILE}},
        )
    )

    async def _tenant_exists(tenant_id: str) -> None:
        assert tenant_id == tenant

    monkeypatch.setattr(ingestion_router, "assert_tenant_exists", _tenant_exists)
    application = FastAPI()
    application.include_router(ingestion_router.router, prefix="/ingestion")
    application.dependency_overrides[ingestion_router.get_config_manager_dependency] = (
        lambda: manager
    )

    await close_redis()
    healthy_redis = aioredis.from_url(redis_container, decode_responses=True)
    await healthy_redis.flushdb()
    s3 = boto3.client(
        "s3",
        endpoint_url=minio_container["endpoint"],
        aws_access_key_id=minio_container["access_key"],
        aws_secret_access_key=minio_container["secret_key"],
        config=Config(signature_version="s3v4"),
        region_name="us-east-1",
    )
    objects_before = {
        item["Key"]
        for item in s3.list_objects_v2(Bucket=minio_container["bucket"]).get(
            "Contents", []
        )
    }

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=application), base_url="http://test"
    ) as client:
        response = await client.post(
            "/ingestion/upload",
            files={"file": ("queue-down.mp4", video_bytes, "video/mp4")},
            data={"tenant_id": tenant},
        )

    assert response.status_code == 503
    assert response.json() == {
        "detail": {
            "error": "ingest_queue_unavailable",
            "message": (
                "The ingest queue did not answer; the upload is stored, retry "
                "to enqueue it."
            ),
            "failure": "ConnectionError",
            "tenant_id": tenant,
        }
    }
    assert str(closed_redis_port) not in response.text
    digest = hashlib.sha256(video_bytes).hexdigest()
    expected_key = f"{tenant}/{digest}.mp4"
    objects_after = {
        item["Key"]
        for item in s3.list_objects_v2(Bucket=minio_container["bucket"]).get(
            "Contents", []
        )
    }
    assert objects_after == objects_before | {expected_key}
    assert (
        s3.get_object(Bucket=minio_container["bucket"], Key=expected_key)["Body"].read()
        == video_bytes
    )
    assert await healthy_redis.xrange(queue.QUEUE_STREAM, min="-", max="+") == []
    await close_redis()
    await healthy_redis.aclose()
    store.close()


# This class stands up its own Vespa, Redis, and MinIO containers. ColQwen
# comes from the collection-owned exact inference resolver.
@pytest.mark.integration
@pytest.mark.requires_docker
@pytest.mark.slow
class TestUploadRealStack:
    """``POST /ingestion/upload`` end-to-end with real Redis + MinIO +
    Vespa + worker + pipeline + actual video bytes."""

    @pytest.mark.parametrize("claim_lm_required", [False], indirect=True)
    @pytest.mark.requires_inference("vllm_omni_embed")
    @pytest.mark.requires_inference("gliner")
    @pytest.mark.asyncio
    async def test_omitted_tenant_default_runs_pipeline_to_exact_vespa_documents(
        self,
        real_stack,
        worker_task,
        http_client,
        upload_video_path,
        upload_config_manager,
        claim_lm_required,
    ):
        from cogniverse_foundation.config.unified_config import (
            BackendConfig,
            BackendProfileConfig,
        )
        from cogniverse_foundation.config.utils import create_default_config_manager

        tenant = f"{TENANT_ID}:{TENANT_ID}"
        selected_profile = f"{PROFILE}_no_text"
        profile_data = json.loads(Path("configs/config.json").read_text())["backend"][
            "profiles"
        ][PROFILE]
        profile_data["pipeline_config"]["transcribe_audio"] = False
        profile_data["pipeline_config"]["generate_descriptions"] = False
        profile_data["strategies"]["transcription"] = {
            "class": "NoTranscriptionStrategy",
            "params": {},
        }
        profile_data["strategies"]["description"] = {
            "class": "NoDescriptionStrategy",
            "params": {},
        }
        profile_override = BackendProfileConfig.from_dict(
            selected_profile,
            profile_data,
        )
        upload_config_manager.set_backend_config(
            BackendConfig(
                tenant_id=tenant,
                profiles={selected_profile: profile_override},
                default_profiles={"video": {"profile": selected_profile}},
            )
        )

        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            reader = create_default_config_manager()
            stored = reader.get_backend_config(tenant)
            if stored.default_profiles == {
                "video": {"profile": selected_profile}
            } and stored.profiles[selected_profile].strategies["transcription"] == {
                "class": "NoTranscriptionStrategy",
                "params": {},
            }:
                break
            await asyncio.sleep(0.2)
        else:
            pytest.fail("tenant pipeline profile did not become readable from Vespa")

        video_bytes = upload_video_path.read_bytes()
        content_digest = hashlib.sha256(video_bytes).hexdigest()
        response = await http_client.post(
            "/ingestion/upload",
            params={"wait": "true", "wait_timeout": 540},
            files={
                "file": (upload_video_path.name, io.BytesIO(video_bytes), "video/mp4")
            },
            data={"backend": "vespa", "tenant_id": TENANT_ID},
        )

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["state"] == "complete"
        assert body["status"] == "success"
        assert body["video_id"] == content_digest
        assert body["chunks_created"] == EXPECTED_CHUNKS
        assert body["documents_fed"] == EXPECTED_CHUNKS
        assert body["graph_nodes"] == 0
        assert body["graph_edges"] == 0
        assert [job.profile for job in worker_task["claimed_jobs"]] == [
            selected_profile
        ]

        expected_ids = {
            f"{content_digest}_seg_{index}" for index in range(EXPECTED_CHUNKS)
        }
        assert (
            _vespa_document_ids(real_stack["vespa_http_port"], PROFILE, TENANT_ID)
            == expected_ids
        )

        bucket = real_stack["bucket"]
        expected_key = f"{tenant}/{content_digest}.mp4"
        assert body["source_url"] == f"s3://{bucket}/{expected_key}"
        assert (
            real_stack["s3"].get_object(Bucket=bucket, Key=expected_key)["Body"].read()
            == video_bytes
        )

    @pytest.mark.requires_inference("vllm_omni_embed")
    @pytest.mark.requires_inference("vllm_llm_student")
    @pytest.mark.requires_inference("vllm_asr")
    @pytest.mark.requires_inference("gliner")
    @pytest.mark.asyncio
    async def test_upload_writes_to_minio_queues_runs_pipeline_and_lands_in_vespa(
        self,
        real_stack,
        worker_task,
        http_client,
        upload_video_path,
        upload_config_manager,
    ):
        from cogniverse_sdk.interfaces.config_store import ConfigScope

        stored_tenant_backend = upload_config_manager.store.get_config(
            tenant_id=f"{TENANT_ID}:{TENANT_ID}",
            scope=ConfigScope.BACKEND,
            service="backend",
            config_key="backend_config",
        )
        assert stored_tenant_backend is None, stored_tenant_backend.config_value

        from cogniverse_runtime.ingestion_worker.queue import QUEUE_STREAM

        video_bytes = upload_video_path.read_bytes()
        content_digest = hashlib.sha256(video_bytes).hexdigest()
        canonical_tenant = f"{TENANT_ID}:{TENANT_ID}"
        bucket = real_stack["bucket"]
        expected_source_url = f"s3://{bucket}/{canonical_tenant}/{content_digest}.mp4"
        expected_sha = (
            f"{canonical_tenant}:"
            + hashlib.sha256(
                f"{expected_source_url}|{PROFILE}|{canonical_tenant}".encode()
            ).hexdigest()[:16]
        )

        async def _queued_fields_while_pending() -> list[dict]:
            while True:
                entries = await real_stack["redis"].xrange(
                    QUEUE_STREAM, min="-", max="+"
                )
                matching = [
                    fields
                    for _message_id, fields in entries
                    if fields["sha"] == expected_sha
                ]
                if matching:
                    return matching
                await asyncio.sleep(0.05)

        queue_observer = asyncio.create_task(_queued_fields_while_pending())
        files = {"file": (upload_video_path.name, io.BytesIO(video_bytes), "video/mp4")}
        data = {"backend": "vespa", "tenant_id": TENANT_ID}
        try:
            resp = await http_client.post(
                "/ingestion/upload",
                params={"wait": "true", "wait_timeout": 540},
                files=files,
                data=data,
            )
        finally:
            queue_observed_pending = queue_observer.done()
            queue_observer.cancel()
        assert resp.status_code == 200, (
            f"Upload returned {resp.status_code}: {resp.text[:500]}"
        )

        body = resp.json()

        assert set(body) == {
            "ingest_id",
            "sha",
            "state",
            "existing",
            "filename",
            "source_url",
            "video_id",
            "chunks_created",
            "documents_fed",
            "status",
            "wait_timed_out",
            "graph_nodes",
            "graph_edges",
            "transcript_dropped_chunks",
            "profile",
            "beside",
        }
        assert body["profile"] == PROFILE
        assert body["beside"] == []
        assert body["transcript_dropped_chunks"] == []
        assert body["state"] == "complete"
        assert body["wait_timed_out"] is False
        assert body["existing"] is False
        assert body["status"] == "success"
        assert body["filename"] == UPLOAD_FILENAME
        assert body["source_url"] == expected_source_url
        assert body["video_id"] == content_digest
        assert body["chunks_created"] == EXPECTED_CHUNKS
        assert body["documents_fed"] == EXPECTED_CHUNKS
        # This profile enables KG extraction and the video's spoken content
        # names real-world entities, so zero nodes means the graph stage
        # silently no-opped. Edge counts depend on LM-extracted claims, so
        # edges are held to the persisted-store round-trip only.
        assert body["graph_nodes"] != 0
        graph_node_docs, graph_edge_docs = _vespa_graph_documents(
            real_stack["vespa_http_port"],
            TENANT_ID,
            expected_nodes=body["graph_nodes"],
            expected_edges=body["graph_edges"],
        )
        assert len(graph_node_docs) == body["graph_nodes"], (
            f"response reports {body['graph_nodes']} graph nodes but the "
            f"tenant's knowledge_graph schema holds {len(graph_node_docs)}"
        )
        assert len(graph_edge_docs) == body["graph_edges"], (
            f"response reports {body['graph_edges']} graph edges but the "
            f"tenant's knowledge_graph schema holds {len(graph_edge_docs)}"
        )
        graph_node_ids = {normalize_name(n["name"]) for n in graph_node_docs}
        for edge in graph_edge_docs:
            assert edge["source_node_id"] in graph_node_ids, (
                f"edge {edge.get('doc_id')!r} references unpersisted source "
                f"node {edge['source_node_id']!r}"
            )
            assert edge["target_node_id"] in graph_node_ids, (
                f"edge {edge.get('doc_id')!r} references unpersisted target "
                f"node {edge['target_node_id']!r}"
            )
        assert {d.get("tenant_id") for d in graph_node_docs + graph_edge_docs} == {
            canonical_tenant
        }
        ingest_id = body["ingest_id"]
        assert re.fullmatch(r"ingest_[0-9a-f]{32}", ingest_id)
        sha = body["sha"]
        assert sha == expected_sha

        # 2. MinIO has the uploaded blob at the s3:// URL.
        key = body["source_url"].split(f"{bucket}/", 1)[1]
        assert key == f"{canonical_tenant}/{content_digest}.mp4"
        head = real_stack["s3"].head_object(Bucket=bucket, Key=key)
        assert head["ContentLength"] == len(video_bytes)
        stored_bytes = (
            real_stack["s3"].get_object(Bucket=bucket, Key=key)["Body"].read()
        )
        assert stored_bytes == video_bytes

        assert queue_observed_pending
        assert queue_observer.result() == [
            {
                "ingest_id": ingest_id,
                "source_url": expected_source_url,
                "profile": PROFILE,
                "tenant_id": canonical_tenant,
                "sha": expected_sha,
            }
        ]
        queue_entries = await real_stack["redis"].xrange(QUEUE_STREAM, min="-", max="+")
        assert [
            fields
            for _message_id, fields in queue_entries
            if fields["ingest_id"] == ingest_id
        ] == []
        assert [job.profile for job in worker_task["claimed_jobs"]] == [PROFILE]

        # 3. Vespa has documents for this tenant under the profile schema.
        vespa_doc_count = _vespa_visit_count(
            real_stack["vespa_http_port"], PROFILE, TENANT_ID
        )
        assert vespa_doc_count == EXPECTED_CHUNKS
        assert _vespa_document_ids(
            real_stack["vespa_http_port"], PROFILE, TENANT_ID
        ) == {f"{content_digest}_seg_{index}" for index in range(EXPECTED_CHUNKS)}

        indexed_titles = _vespa_video_titles(
            real_stack["vespa_http_port"], PROFILE, TENANT_ID
        )
        assert indexed_titles == {UPLOAD_FILENAME}, (
            f"indexed video_title(s) {indexed_titles} should equal the upload "
            f"filename {UPLOAD_FILENAME!r}"
        )

        # Every indexed document records the canonical s3:// source_url the
        # upload wrote to MinIO — NOT the file:// temp path the worker localized
        # to. Answer-time keyframe resolution derives the object-store bucket
        # from a hit's own source_url, so a file:// value would make keyframes
        # unfetchable at answer time.
        indexed_source_urls = _vespa_source_urls(
            real_stack["vespa_http_port"], PROFILE, TENANT_ID
        )
        assert indexed_source_urls == {body["source_url"]}, (
            f"indexed source_url(s) {indexed_source_urls} should equal the "
            f"upload's s3:// URL {body['source_url']!r}; a file:// value means "
            "the worker recorded the localized temp path"
        )

        # 4. Status stream — full event history, ordered.
        status_resp = await http_client.get(f"/ingestion/{ingest_id}/status")
        assert status_resp.status_code == 200
        status = status_resp.json()
        assert status["state"] == "complete"
        states = [e["state"] for e in status["history"]]
        assert states == ["queued", "running", "complete"]
        # The terminal complete event carries the same ingest_id back.
        assert status["latest"]["ingest_id"] == ingest_id

        # 5. Idempotency state in Redis.
        done = await real_stack["redis"].get(f"ingest:done:{sha}")
        assert done == ingest_id
        assert await real_stack["redis"].get(f"ingest:by_sha:{sha}") is None

        # 6. The worker's job span landed in the test-owned collector — the
        # stack's telemetry must export to the Phoenix this fixture provides,
        # never the default localhost:4317.
        from phoenix.client import Client as PhoenixClient
        from phoenix.client.types.spans import SpanQuery

        phoenix = PhoenixClient(base_url=real_stack["phoenix_http_endpoint"])
        query = SpanQuery().where("name == 'pipeline.worker.process_job'")
        span_deadline = time.time() + 30
        worker_span = None
        while time.time() < span_deadline:
            spans_df = phoenix.spans.get_spans_dataframe(
                project_identifier=f"cogniverse-{canonical_tenant}",
                query=query,
                timeout=10,
            )
            if spans_df is not None and not spans_df.empty:
                worker_span = spans_df.iloc[0]
                break
            time.sleep(1)
        assert worker_span is not None, (
            "pipeline.worker.process_job span did not arrive in the test "
            f"Phoenix project cogniverse-{canonical_tenant} within 30s"
        )

        # 7. Re-upload the same bytes via /upload. Content-addressable keying
        # maps the identical bytes to the SAME s3:// URL → the same idempotency
        # sha → a cache hit on the completed run. No second pipeline runs, so
        # the index is not doubled. (A uuid key defeated this and re-ran every
        # upload; source-URL idempotency is also exercised directly by
        # ``test_resubmit_same_source_url_hits_idempotency``.)
        files2 = {
            "file": (upload_video_path.name, io.BytesIO(video_bytes), "video/mp4")
        }
        resp2 = await http_client.post(
            "/ingestion/upload",
            params={"wait": "true", "wait_timeout": 540},
            files=files2,
            data=data,
        )
        assert resp2.status_code == 200, resp2.text
        body2 = resp2.json()
        assert body2 == {
            "ingest_id": ingest_id,
            "sha": sha,
            "state": "complete",
            "existing": True,
            "filename": UPLOAD_FILENAME,
            "source_url": expected_source_url,
            "video_id": content_digest,
            "chunks_created": EXPECTED_CHUNKS,
            "documents_fed": EXPECTED_CHUNKS,
            "status": "success",
            "wait_timed_out": False,
            # The echo surfaces the first run's terminal record verbatim.
            "graph_nodes": body["graph_nodes"],
            "graph_edges": body["graph_edges"],
            "transcript_dropped_chunks": body["transcript_dropped_chunks"],
            "profile": PROFILE,
            "beside": [],
        }
        indexed_titles_2 = _vespa_video_titles(
            real_stack["vespa_http_port"], PROFILE, TENANT_ID
        )
        assert indexed_titles_2 == {UPLOAD_FILENAME}, (
            f"re-upload with a different filename must not change the persisted "
            f"title; got {indexed_titles_2}"
        )
        vespa_doc_count_2 = _vespa_visit_count(
            real_stack["vespa_http_port"], PROFILE, TENANT_ID
        )
        # The cache hit skipped the pipeline entirely — count unchanged.
        assert vespa_doc_count_2 == vespa_doc_count, (
            f"Re-upload of identical bytes must not double the index: was "
            f"{vespa_doc_count}, now {vespa_doc_count_2}"
        )

    @pytest.mark.requires_inference("vllm_omni_embed")
    @pytest.mark.requires_inference("vllm_llm_student")
    @pytest.mark.requires_inference("gliner")
    @pytest.mark.asyncio
    async def test_resubmit_same_source_url_hits_idempotency(
        self, real_stack, worker_task, http_client, upload_video_path
    ):
        """The /upload path computes the idempotency sha on the s3:// URL it
        writes. Verify idempotency explicitly by calling enqueue_ingestion
        with the SAME source_url twice — the second call must return the first
        run's ingest_id instead of enqueuing a new one."""
        from cogniverse_runtime.ingestion_worker.submit_api import enqueue_ingestion
        from cogniverse_runtime.task_events import TaskEventStore

        # First, upload once via /upload to get a real source_url.
        video_bytes = upload_video_path.read_bytes()
        files = {"file": (upload_video_path.name, io.BytesIO(video_bytes), "video/mp4")}
        data = {"profile": PROFILE, "backend": "vespa", "tenant_id": TENANT_ID}
        first_resp = await http_client.post(
            "/ingestion/upload",
            params={"wait": "true", "wait_timeout": 540},
            files=files,
            data=data,
        )
        assert first_resp.status_code == 200
        first_body = first_resp.json()
        assert first_body["state"] == "complete", (
            f"first upload must complete so it marks the idempotency record; "
            f"got {first_body!r}"
        )
        source_url = first_body["source_url"]
        first_id = first_body["ingest_id"]

        # Re-submit via the helper with the SAME source_url — should
        # hit the idempotency cache and return first_id. The /upload route
        # canonicalizes the tenant (require_tenant_id) before computing the
        # idempotency sha, so the re-submit must do the same to match it.
        from cogniverse_core.common.tenant_utils import require_tenant_id

        result = await enqueue_ingestion(
            real_stack["redis"],
            task_events=TaskEventStore(real_stack["redis"]),
            source_url=source_url,
            filename=UPLOAD_FILENAME,
            profile=PROFILE,
            tenant_id=require_tenant_id(TENANT_ID, source="test"),
        )
        assert result.existing is True, (
            f"Re-submit with same source_url should be a cache hit, got {result}"
        )
        assert result.ingest_id == first_id
        # No new ingest_id was minted, no new pipeline run.

    @pytest.mark.requires_inference("vllm_omni_embed")
    @pytest.mark.requires_inference("vllm_llm_student")
    @pytest.mark.requires_inference("vllm_asr")
    @pytest.mark.requires_inference("gliner")
    @pytest.mark.asyncio
    async def test_a_recreated_tenant_ingests_the_same_upload_afresh(
        self,
        real_stack,
        worker_task,
        http_client,
        upload_video_path,
        process_task_events,
        redis_container,
    ):
        """Upload a file, delete the tenant, create it again and upload the
        same bytes: the second upload is a new ingest that runs the pipeline
        and lands the file's documents in the recreated tenant's schema,
        instead of answering the deleted tenant's completed run."""
        import redis.asyncio as aioredis

        from cogniverse_agents.routing.annotation_queue import AnnotationQueue
        from cogniverse_runtime.admin import tenant_manager
        from cogniverse_runtime.admin.models import CreateTenantRequest
        from cogniverse_runtime.cluster_events import ClusterEvents
        from cogniverse_runtime.ingestion_worker import idempotency, queue

        canonical_tenant = f"{TENANT_ID}:{TENANT_ID}"
        video_bytes = upload_video_path.read_bytes()
        content_digest = hashlib.sha256(video_bytes).hexdigest()
        expected_ids = {
            f"{content_digest}_seg_{index}" for index in range(EXPECTED_CHUNKS)
        }

        async def _upload():
            response = await http_client.post(
                "/ingestion/upload",
                params={"wait": "true", "wait_timeout": 540},
                files={
                    "file": (
                        upload_video_path.name,
                        io.BytesIO(video_bytes),
                        "video/mp4",
                    )
                },
                data={"profile": PROFILE, "backend": "vespa", "tenant_id": TENANT_ID},
            )
            assert response.status_code == 200, response.text
            return response.json()

        async def _tenant_ingest_keys() -> list:
            redis = real_stack["redis"]
            keys = []
            for prefix in (
                idempotency.DONE_KEY_PREFIX,
                idempotency.INFLIGHT_KEY_PREFIX,
                idempotency.SUBMITTED_KEY_PREFIX,
            ):
                keys += [
                    key
                    async for key in redis.scan_iter(
                        match=f"{prefix}{canonical_tenant}:*"
                    )
                ]
            for key in (
                queue.tenant_ingests_key(canonical_tenant),
                queue.active_key(canonical_tenant),
            ):
                if await redis.exists(key):
                    keys.append(key)
            return sorted(keys)

        first = await _upload()
        first_documents = _vespa_document_ids(
            real_stack["vespa_http_port"], PROFILE, TENANT_ID
        )
        first_record = await queue.read_terminal_record(
            real_stack["redis"], first["ingest_id"]
        )

        events_client = aioredis.from_url(redis_container, decode_responses=True)
        events = ClusterEvents(
            redis_container,
            "upload-test-worker",
            {"tenant_deleted": tenant_manager.release_deleted_tenant},
            channel=f"cogniverse:test-events:{os.getpid()}",
        )
        await events.start()
        previous = (
            tenant_manager._cluster_events,
            tenant_manager._task_events,
            tenant_manager._annotation_queue,
            tenant_manager._ingestion_redis,
        )
        tenant_manager.set_cluster_events(events)
        tenant_manager.set_task_event_store(process_task_events)
        tenant_manager.set_annotation_queue(AnnotationQueue(events_client))
        tenant_manager.set_ingestion_redis(real_stack["redis"])
        try:
            deleted = await tenant_manager.delete_tenant_internal(canonical_tenant)
            after_delete = await _tenant_ingest_keys()
            terminal_after_delete = await queue.read_terminal_record(
                real_stack["redis"], first["ingest_id"]
            )
            await tenant_manager.create_tenant(
                CreateTenantRequest(tenant_id=TENANT_ID, created_by="test")
            )
            second = await _upload()
        finally:
            tenant_manager.set_cluster_events(previous[0])
            tenant_manager.set_task_event_store(previous[1])
            tenant_manager.set_annotation_queue(previous[2])
            tenant_manager.set_ingestion_redis(previous[3])
            await events.close()
            await events_client.aclose()

        assert (first["state"], first["chunks_created"]) == ("complete", 3)
        assert first_documents == expected_ids
        assert first_record["state"] == "complete"
        assert deleted["status"] == "deleted"
        assert (after_delete, terminal_after_delete) == ([], None)
        assert (
            second["existing"],
            second["state"],
            second["status"],
            second["chunks_created"],
            second["documents_fed"],
            second["video_id"],
        ) == (False, "complete", "success", 3, 3, content_digest)
        assert second["ingest_id"] != first["ingest_id"]
        assert second["sha"] == first["sha"]
        assert (
            _vespa_document_ids(real_stack["vespa_http_port"], PROFILE, TENANT_ID)
            == expected_ids
        )
        assert (
            _vespa_visit_count(real_stack["vespa_http_port"], PROFILE, TENANT_ID) == 3
        )

    @pytest.mark.asyncio
    async def test_an_upload_of_a_tenant_being_deleted_answers_410(
        self, real_stack, http_client, upload_video_path
    ):
        """Once a tenant's delete has begun clearing its ingest state, an
        upload naming it is refused with 410 and queues nothing."""
        from cogniverse_runtime.ingestion_worker import idempotency, queue

        canonical_tenant = f"{TENANT_ID}:{TENANT_ID}"
        redis = real_stack["redis"]
        await idempotency.delete_tenant_state(redis, canonical_tenant)
        depth = await queue.queue_depth(redis)
        try:
            response = await http_client.post(
                "/ingestion/upload",
                files={
                    "file": (
                        upload_video_path.name,
                        io.BytesIO(upload_video_path.read_bytes()),
                        "video/mp4",
                    )
                },
                data={"profile": PROFILE, "backend": "vespa", "tenant_id": TENANT_ID},
            )
            queued = await queue.queue_depth(redis)
            index = await redis.exists(queue.tenant_ingests_key(canonical_tenant))
        finally:
            await idempotency.clear_tenant_deleted(redis, canonical_tenant)

        assert (response.status_code, response.json()) == (
            410,
            {
                "detail": {
                    "error": "tenant_deleted",
                    "message": f"Tenant {canonical_tenant} has been deleted; its "
                    "uploads are not ingested until it is created again.",
                    "failure": "IngestTenantDeletedError",
                    "tenant_id": canonical_tenant,
                }
            },
        )
        assert (queued, index) == (depth, 0)

    @pytest.mark.asyncio
    async def test_an_empty_file_is_refused_and_queues_nothing(
        self, real_stack, http_client
    ):
        """An empty file has nothing to index: the upload answers 400 naming
        it and nothing reaches the queue, rather than a job that fails in
        segmentation."""
        from cogniverse_runtime.ingestion_worker import queue

        canonical_tenant = f"{TENANT_ID}:{TENANT_ID}"
        redis = real_stack["redis"]
        depth = await queue.queue_depth(redis)

        response = await http_client.post(
            "/ingestion/upload",
            files={"file": ("empty.mp4", io.BytesIO(b""), "video/mp4")},
            data={"profile": PROFILE, "backend": "vespa", "tenant_id": TENANT_ID},
        )

        assert (response.status_code, response.json()) == (
            400,
            {"detail": "Upload empty.mp4 is empty; there is nothing to index."},
        )
        assert (
            await queue.queue_depth(redis),
            await redis.exists(queue.tenant_ingests_key(canonical_tenant)),
        ) == (depth, 0)

    @staticmethod
    def _blank_system_config_field(monkeypatch, **overrides):
        """Route infra checks read SystemConfig (the authoritative source),
        not process env — blank the field there."""
        import dataclasses

        from cogniverse_foundation.config.manager import ConfigManager

        real_get = ConfigManager.get_system_config

        def patched(self):
            return dataclasses.replace(real_get(self), **overrides)

        monkeypatch.setattr(ConfigManager, "get_system_config", patched)

    @pytest.mark.asyncio
    async def test_upload_503_when_minio_config_missing(
        self, real_stack, http_client, monkeypatch
    ):
        """Without SystemConfig.minio_endpoint the upload must fail fast —
        the legacy in-process path is gone, so missing infra config can't
        silently downgrade to a different code path."""
        self._blank_system_config_field(monkeypatch, minio_endpoint="")
        files = {
            "file": (UPLOAD_FILENAME, io.BytesIO(b"x"), "video/mp4"),
        }
        resp = await http_client.post(
            "/ingestion/upload",
            files=files,
            data={"profile": PROFILE, "tenant_id": TENANT_ID},
        )
        assert resp.status_code == 503
        body = resp.json()
        # The route reports the missing SystemConfig fields (lowercase keys).
        assert "minio_endpoint" in body["detail"]["missing_env"]

    @pytest.mark.asyncio
    async def test_upload_503_when_redis_config_missing(
        self, real_stack, http_client, monkeypatch
    ):
        self._blank_system_config_field(monkeypatch, redis_url="")
        files = {"file": (UPLOAD_FILENAME, io.BytesIO(b"x"), "video/mp4")}
        resp = await http_client.post(
            "/ingestion/upload",
            files=files,
            data={"profile": PROFILE, "tenant_id": TENANT_ID},
        )
        assert resp.status_code == 503
        body = resp.json()
        assert "redis_url" in body["detail"]["missing_env"]

    @pytest.mark.asyncio
    async def test_upload_503_when_minio_env_drifts_from_config(
        self, real_stack, http_client, monkeypatch
    ):
        """SystemConfig advertises MinIO but the process env lacks the
        credentials — the route must answer a retryable 503, not a raw
        RuntimeError/500."""
        monkeypatch.delenv("MINIO_ENDPOINT", raising=False)
        files = {"file": (UPLOAD_FILENAME, io.BytesIO(b"x"), "video/mp4")}
        resp = await http_client.post(
            "/ingestion/upload",
            files=files,
            data={"profile": PROFILE, "tenant_id": TENANT_ID},
        )
        assert resp.status_code == 503
        body = resp.json()
        assert "MINIO_ENDPOINT" in body["detail"]["message"]


async def _graph_stub_processor(job) -> dict:
    """Injectable processor standing in for the real pipeline: it returns an
    envelope with graph counts already stamped, exactly as the worker's
    per-segment KG extraction does. Exercises worker._summarise -> terminal
    event -> route wait=true response without needing the LLM/graph backend."""
    return {
        "video_id": "vgraph",
        "documents_fed": 1,
        "results": {"transcript": {"segments": [{"id": 0}]}},
        "graph_nodes": 7,
        "graph_edges": 3,
    }


@pytest_asyncio.fixture
async def graph_stub_worker(real_stack):
    from cogniverse_core.redis_client import get_redis
    from cogniverse_runtime.ingestion_worker.worker import WorkerConfig, _claim_loop

    stop = asyncio.Event()
    config = WorkerConfig()
    config.claim_block_ms = 200
    redis = await get_redis(os.environ["REDIS_URL"])
    task = asyncio.create_task(
        _claim_loop(redis, config, stop, processor=_graph_stub_processor)
    )
    yield task
    stop.set()
    try:
        await asyncio.wait_for(task, timeout=5)
    except asyncio.TimeoutError:
        task.cancel()


@pytest.mark.integration
class TestUploadGraphCounts:
    """wait=true must surface the worker's real per-segment KG counts, not the
    dead route re-extraction that always reported 0."""

    @pytest.mark.asyncio
    async def test_wait_true_surfaces_worker_graph_counts(
        self, real_stack, graph_stub_worker, http_client
    ):
        content = b"graphcounts-" + os.urandom(12)  # unique -> distinct sha
        files = {
            "file": (f"g_{os.urandom(4).hex()}.mp4", io.BytesIO(content), "video/mp4")
        }
        data = {"profile": PROFILE, "backend": "vespa", "tenant_id": TENANT_ID}
        resp = await http_client.post(
            "/ingestion/upload",
            params={"wait": "true", "wait_timeout": 60, "force": "true"},
            files=files,
            data=data,
        )
        assert resp.status_code == 200, f"{resp.status_code}: {resp.text[:500]}"
        body = resp.json()
        assert body["state"] == "complete", body
        assert body["status"] == "success"
        # The worker stamped these; the route surfaces them verbatim (old route
        # re-extracted on a payload with no 'results' and always got 0).
        assert body["graph_nodes"] == 7
        assert body["graph_edges"] == 3


@pytest.fixture
def stored_names(minio_container, monkeypatch):
    """The upload helper bound to this module's MinIO, and a reader of what
    the bucket holds for a tenant: ``{key: (stored file name, bytes)}``."""
    import boto3
    from botocore.client import Config

    from cogniverse_runtime.ingestion_worker import minio_client

    monkeypatch.setenv("MINIO_ENDPOINT", minio_container["endpoint"])
    monkeypatch.setenv("MINIO_ACCESS_KEY", minio_container["access_key"])
    monkeypatch.setenv("MINIO_SECRET_KEY", minio_container["secret_key"])
    monkeypatch.setenv("MINIO_DEFAULT_BUCKET", minio_container["bucket"])
    s3 = boto3.client(
        "s3",
        endpoint_url=minio_container["endpoint"],
        aws_access_key_id=minio_container["access_key"],
        aws_secret_access_key=minio_container["secret_key"],
        config=Config(signature_version="s3v4"),
        region_name="us-east-1",
    )
    bucket = minio_container["bucket"]

    def held(tenant_id: str) -> dict:
        listed = s3.list_objects_v2(Bucket=bucket, Prefix=f"{tenant_id}/")
        return {
            entry["Key"]: (
                s3.head_object(Bucket=bucket, Key=entry["Key"])["Metadata"][
                    "original_filename"
                ],
                s3.get_object(Bucket=bucket, Key=entry["Key"])["Body"].read(),
            )
            for entry in listed.get("Contents", [])
        }

    return minio_client, held


@pytest.mark.integration
class TestReplacedUploadName:
    """Re-uploading the same bytes keeps the stored file name; replacing them
    stores the name they arrive under."""

    def test_replace_renames_the_stored_object_and_a_plain_reupload_does_not(
        self, stored_names
    ):
        minio_client, held = stored_names
        tenant = f"rename_{os.urandom(4).hex()}:t"
        content = b"renamed-" + os.urandom(12)
        key = f"{tenant}/{hashlib.sha256(content).hexdigest()}.wav"

        first = minio_client.upload_bytes(content, tenant_id=tenant, filename="a.wav")
        assert held(tenant) == {key: ("a.wav", content)}

        plain = minio_client.upload_bytes(content, tenant_id=tenant, filename="b.wav")
        assert held(tenant) == {key: ("a.wav", content)}

        replaced = minio_client.upload_bytes(
            content, tenant_id=tenant, filename="c.wav", replace=True
        )
        assert held(tenant) == {key: ("c.wav", content)}
        assert {first, plain, replaced} == {
            f"s3://{os.environ['MINIO_DEFAULT_BUCKET']}/{key}"
        }
        assert minio_client.get_original_filename(replaced) == "c.wav"

    def test_concurrent_replaces_leave_one_whole_object_under_one_of_the_names(
        self, stored_names
    ):
        import threading

        minio_client, held = stored_names
        tenant = f"rename_{os.urandom(4).hex()}:t"
        content = b"raced-" + os.urandom(4096)
        key = f"{tenant}/{hashlib.sha256(content).hexdigest()}.wav"
        names = [f"take_{n}.wav" for n in range(8)]
        barrier = threading.Barrier(len(names))
        urls, errors = [], []

        def replace(name: str) -> None:
            barrier.wait()
            try:
                urls.append(
                    minio_client.upload_bytes(
                        content, tenant_id=tenant, filename=name, replace=True
                    )
                )
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=replace, args=(name,)) for name in names]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert errors == []
        assert len(urls) == 8
        stored = held(tenant)
        assert list(stored) == [key]
        assert stored[key][1] == content
        assert names.count(stored[key][0]) == 1

    def test_a_replace_against_a_dead_store_raises_and_the_name_survives(
        self, stored_names, monkeypatch
    ):
        from botocore.exceptions import EndpointConnectionError

        minio_client, held = stored_names
        tenant = f"rename_{os.urandom(4).hex()}:t"
        content = b"kept-" + os.urandom(12)
        key = f"{tenant}/{hashlib.sha256(content).hexdigest()}.wav"
        minio_client.upload_bytes(content, tenant_id=tenant, filename="a.wav")

        live = os.environ["MINIO_ENDPOINT"]
        monkeypatch.setenv("MINIO_ENDPOINT", f"http://127.0.0.1:{_free_port()}")
        with pytest.raises(EndpointConnectionError):
            minio_client.upload_bytes(
                content, tenant_id=tenant, filename="b.wav", replace=True
            )
        monkeypatch.setenv("MINIO_ENDPOINT", live)

        assert held(tenant) == {key: ("a.wav", content)}

    @pytest.mark.asyncio
    async def test_a_forced_upload_under_a_new_name_reaches_the_worker_as_that_name(
        self, real_stack, http_client, monkeypatch
    ):
        from cogniverse_core.redis_client import get_redis
        from cogniverse_runtime.ingestion_worker import minio_client
        from cogniverse_runtime.ingestion_worker.worker import (
            WorkerConfig,
            _claim_loop,
        )

        seen: list[str] = []

        async def _name_recording_processor(job) -> dict:
            seen.append(
                await asyncio.to_thread(
                    minio_client.get_original_filename, job.source_url
                )
            )
            return {"video_id": "renamed", "documents_fed": 1, "results": {}}

        stop = asyncio.Event()
        config = WorkerConfig()
        config.claim_block_ms = 200
        redis = await get_redis(os.environ["REDIS_URL"])
        worker = asyncio.create_task(
            _claim_loop(redis, config, stop, processor=_name_recording_processor)
        )
        content = b"route-renamed-" + os.urandom(12)
        data = {"profile": PROFILE, "backend": "vespa", "tenant_id": TENANT_ID}
        try:
            bodies = []
            for name, force in (
                ("old_name.mp4", "false"),
                ("new_name.mp4", "true"),
                ("third_name.mp4", "false"),
            ):
                resp = await http_client.post(
                    "/ingestion/upload",
                    params={"wait": "true", "wait_timeout": 60, "force": force},
                    files={"file": (name, io.BytesIO(content), "video/mp4")},
                    data=data,
                )
                assert resp.status_code == 200, f"{resp.status_code}: {resp.text[:500]}"
                bodies.append(resp.json())
        finally:
            stop.set()
            try:
                await asyncio.wait_for(worker, timeout=5)
            except asyncio.TimeoutError:
                worker.cancel()

        assert [(b["state"], b["existing"]) for b in bodies] == [
            ("complete", False),
            ("complete", False),
            ("complete", True),
        ]
        assert seen == ["old_name.mp4", "new_name.mp4"]
        assert len({b["source_url"] for b in bodies}) == 1
        assert minio_client.get_original_filename(bodies[0]["source_url"]) == (
            "new_name.mp4"
        )


@pytest.mark.integration
class TestMinioOffload:
    """The sync MinIO put_object must run off the event loop so a large
    transfer doesn't freeze the runtime."""

    @pytest.mark.asyncio
    async def test_upload_bytes_runs_off_the_event_loop(
        self, real_stack, http_client, monkeypatch
    ):
        import threading

        import cogniverse_runtime.ingestion_worker.minio_client as mc

        _orig = mc.upload_bytes
        recorded = {}

        def _wrapped(*a, **k):
            recorded["thread"] = threading.get_ident()
            return _orig(*a, **k)  # still hits real MinIO — boundary preserved

        monkeypatch.setattr(mc, "upload_bytes", _wrapped)

        loop_thread = threading.get_ident()
        content = b"minio-offload-" + os.urandom(12)
        files = {
            "file": (f"m_{os.urandom(4).hex()}.mp4", io.BytesIO(content), "video/mp4")
        }
        data = {"profile": PROFILE, "backend": "vespa", "tenant_id": TENANT_ID}
        resp = await http_client.post(
            "/ingestion/upload",
            params={"wait": "false", "force": "true"},
            files=files,
            data=data,
        )
        assert resp.status_code in (200, 202), f"{resp.status_code}: {resp.text[:300]}"
        assert set(recorded) == {"thread"}
        # to_thread offload => real MinIO put ran on a worker thread, not the loop.
        assert recorded["thread"] != loop_thread


SECOND_UPLOAD_FILENAME = "second-real-video.mp4"
SECOND_EXPECTED_CHUNKS = 2
OTHER_TENANT_ID = "test_upload_queue_other"


@pytest.fixture(scope="module")
def second_video_path(tmp_path_factory) -> Path:
    """A 45-second cut of the tracked video: other bytes than
    ``upload_video_path``, two 30-second chunks."""
    output_path = tmp_path_factory.mktemp("upload-second-video") / (
        SECOND_UPLOAD_FILENAME
    )
    subprocess.run(
        [
            "ffmpeg",
            "-stream_loop",
            "-1",
            "-i",
            str(SOURCE_VIDEO_PATH),
            "-t",
            "45",
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-y",
            str(output_path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return output_path


@pytest_asyncio.fixture
async def graph_factory(real_stack, upload_config_manager, monkeypatch):
    """The worker's GraphManager factory on the graph router, as a running
    worker installs it."""
    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
    from cogniverse_runtime.ingestion_worker import worker
    from cogniverse_runtime.routers import graph as graph_router

    monkeypatch.setattr(worker, "_GRAPH_FACTORY_INSTALLED", False)
    monkeypatch.setattr(graph_router, "_graph_manager_factory", None)
    worker._ensure_graph_manager_factory(
        upload_config_manager, FilesystemSchemaLoader(Path("configs/schemas"))
    )
    return graph_router


def _stored_keys(real_stack, tenant: str, item_ids: set) -> set:
    """Every object key under ``tenant`` naming one of ``item_ids``."""
    pages = (
        real_stack["s3"]
        .get_paginator("list_objects_v2")
        .paginate(Bucket=real_stack["bucket"], Prefix=f"{tenant}/")
    )
    return {
        entry["Key"]
        for page in pages
        for entry in page.get("Contents", [])
        if any(item_id in entry["Key"] for item_id in item_ids)
    }


async def _upload_stub_item(http_client, name: str) -> dict:
    """Upload random bytes through the stub worker; the item's id, object key
    and idempotency key."""
    content = b"delete-item-" + os.urandom(16)
    response = await http_client.post(
        "/ingestion/upload",
        params={"wait": "true", "wait_timeout": 60},
        files={"file": (name, io.BytesIO(content), "video/mp4")},
        data={"profile": PROFILE, "backend": "vespa", "tenant_id": TENANT_ID},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["state"] == "complete", body
    item_id = hashlib.sha256(content).hexdigest()
    return {
        "item_id": item_id,
        "key": f"{TENANT_ID}:{TENANT_ID}/{item_id}.mp4",
        "sha": body["sha"],
    }


class _UnitVectors:
    """One fixed vector per node text: the tests that seed the graph through
    ``GraphManager.upsert`` read the stored graph, not what embedded it."""

    def encode(self, texts, is_query=False, titles=None):
        import numpy as np

        return np.asarray([[1.0] + [0.0] * 767] * len(texts), dtype=np.float32)


_NO_GRAPH = {"graph_edges": 0, "graph_mentions": 0, "graph_nodes": 0}


async def _two_items_naming_one_entity(http_client, graph_factory, monkeypatch) -> dict:
    """Two stored items whose graphs each hold a node of their own, an edge
    from it and a mention on one node both name. Returns the items as
    ``gone`` and ``kept``, their ``manager`` and the node names."""
    from cogniverse_agents.graph.graph_schema import (
        Edge,
        ExtractionResult,
        Mention,
        Node,
    )

    canonical = f"{TENANT_ID}:{TENANT_ID}"
    gone = await _upload_stub_item(http_client, "gone.mp4")
    kept = await _upload_stub_item(http_client, "kept.mp4")
    manager = await asyncio.to_thread(graph_factory.get_graph_manager, canonical, True)
    monkeypatch.setattr(manager, "_encoder", _UnitVectors())
    tag = os.urandom(6).hex()
    names = {
        "shared": f"Shared Harbour {tag}",
        "gone": f"Gone Pier {tag}",
        "kept": f"Kept Pier {tag}",
    }

    def extracted(item_id: str, own: str) -> ExtractionResult:
        segment = f"{item_id}_seg_0"
        return ExtractionResult(
            source_doc_id=item_id,
            nodes=[
                Node(
                    tenant_id=canonical,
                    name=name,
                    kind="entity",
                    label="Location",
                    mentions=[
                        Mention(
                            source_doc_id=item_id,
                            segment_id=segment,
                            ts_start=0.0,
                            ts_end=6.0,
                            modality="transcript",
                            evidence_span=f"{name} comes into view",
                        )
                    ],
                )
                for name in (names["shared"], own)
            ],
            edges=[
                Edge(
                    tenant_id=canonical,
                    source=own,
                    target=names["shared"],
                    relation="part_of",
                    evidence_span=f"{own} belongs to {names['shared']}",
                    segment_id=segment,
                    ts_start=0.0,
                    ts_end=6.0,
                    modality="transcript",
                    source_doc_id=item_id,
                )
            ],
        )

    for item, own in ((gone, names["gone"]), (kept, names["kept"])):
        upserted = await asyncio.to_thread(
            manager.upsert, extracted(item["item_id"], own)
        )
        assert upserted == {"nodes_upserted": 2, "edges_upserted": 1, "failed_ids": []}
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and [
        len(manager._visit("edge", top_k=400, source_doc_id=item["item_id"]))
        for item in (gone, kept)
    ] != [1, 1]:
        await asyncio.sleep(1)
    return {"gone": gone, "kept": kept, "manager": manager, "names": names}


def _node_mention_sources(port: int, name: str):
    """The source of each mention the node named ``name`` stores, or None
    when the tenant's graph holds no such node."""
    canonical = f"{TENANT_ID}_{TENANT_ID}"
    response = requests.get(
        f"http://localhost:{port}/document/v1/graph_content/"
        f"knowledge_graph_{canonical}/docid/kg_node_{canonical}_{normalize_name(name)}",
        timeout=15,
    )
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return [
        mention["source_doc_id"]
        for mention in json.loads(response.json()["fields"]["mentions"])
    ]


@pytest.mark.integration
@pytest.mark.requires_docker
class TestDeleteItem:
    """``DELETE /ingestion/items/{item_id}`` against real Redis, MinIO, Vespa."""

    @pytest.mark.slow
    @pytest.mark.requires_inference("vllm_omni_embed")
    @pytest.mark.requires_inference("vllm_llm_student")
    @pytest.mark.requires_inference("vllm_asr")
    @pytest.mark.requires_inference("gliner")
    @pytest.mark.asyncio
    async def test_a_delete_removes_one_item_and_the_same_file_uploads_as_new(
        self,
        real_stack,
        worker_task,
        http_client,
        upload_video_path,
        second_video_path,
        upload_config_manager,
    ):
        from cogniverse_core.registries.backend_registry import BackendRegistry
        from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
        from cogniverse_runtime.admin import tenant_manager
        from cogniverse_runtime.admin.models import CreateTenantRequest
        from cogniverse_runtime.ingestion_worker import idempotency

        canonical = f"{TENANT_ID}:{TENANT_ID}"
        port = real_stack["vespa_http_port"]
        redis = real_stack["redis"]

        async def upload(path: Path) -> dict:
            response = await http_client.post(
                "/ingestion/upload",
                params={"wait": "true", "wait_timeout": 540},
                files={"file": (path.name, io.BytesIO(path.read_bytes()), "video/mp4")},
                data={"profile": PROFILE, "backend": "vespa", "tenant_id": TENANT_ID},
            )
            assert response.status_code == 200, response.text
            return response.json()

        def edges() -> dict:
            schema = f"knowledge_graph_{TENANT_ID}_{TENANT_ID}"
            response = requests.get(
                f"http://localhost:{port}/search/",
                params={
                    "yql": f'select * from {schema} where doc_type contains "edge"',
                    "hits": 400,
                },
                timeout=15,
            )
            response.raise_for_status()
            return {
                child["fields"]["doc_id"]: child["fields"]["source_doc_id"]
                for child in response.json()["root"].get("children", [])
            }

        kept_id = hashlib.sha256(second_video_path.read_bytes()).hexdigest()
        gone_id = hashlib.sha256(upload_video_path.read_bytes()).hexdigest()
        kept_documents = {f"{kept_id}_seg_{i}" for i in range(SECOND_EXPECTED_CHUNKS)}
        gone_documents = {f"{gone_id}_seg_{i}" for i in range(EXPECTED_CHUNKS)}

        kept = await upload(second_video_path)
        first = await upload(upload_video_path)
        assert (kept["state"], first["state"]) == ("complete", "complete")
        documents_before = _vespa_document_ids(port, PROFILE, TENANT_ID)
        assert {
            d for d in documents_before if d.startswith((kept_id, gone_id))
        } == kept_documents | gone_documents

        def node_sources() -> dict:
            schema = f"knowledge_graph_{TENANT_ID}_{TENANT_ID}"
            response = requests.get(
                f"http://localhost:{port}/search/",
                params={
                    "yql": f'select * from {schema} where doc_type contains "node"',
                    "hits": 400,
                },
                timeout=15,
            )
            response.raise_for_status()
            return {
                child["fields"]["doc_id"]: [
                    mention["source_doc_id"]
                    for mention in json.loads(child["fields"]["mentions"])
                ]
                for child in response.json()["root"].get("children", [])
            }

        edges_before = edges()
        gone_edges = {d for d, source in edges_before.items() if source == gone_id}
        nodes_before = node_sources()
        nodes_without_gone = {
            doc_id: [source for source in sources if source != gone_id]
            for doc_id, sources in nodes_before.items()
        }
        nodes_after = {
            doc_id: sources
            for doc_id, sources in nodes_without_gone.items()
            if sources or not nodes_before[doc_id]
        }
        assert {source for sources in nodes_before.values() for source in sources} == {
            kept_id,
            gone_id,
        }
        assert _stored_keys(real_stack, canonical, {kept_id, gone_id}) == {
            f"{canonical}/{kept_id}.mp4",
            f"{canonical}/{gone_id}.mp4",
        }

        deleted = await http_client.delete(
            f"/ingestion/items/{gone_id}", params={"tenant_id": TENANT_ID}
        )
        assert deleted.status_code == 200, deleted.text
        assert deleted.json() == {
            "tenant_id": canonical,
            "item_id": gone_id,
            "documents": {PROFILE: EXPECTED_CHUNKS},
            "graph_edges": len(gone_edges),
            "graph_mentions": sum(
                sources.count(gone_id) for sources in nodes_before.values()
            ),
            "graph_nodes": len(nodes_before) - len(nodes_after),
            "markers": 1,
            "objects": 1,
        }
        assert (
            _vespa_document_ids(port, PROFILE, TENANT_ID)
            == documents_before - gone_documents
        )
        assert set(edges()) == set(edges_before) - gone_edges
        assert node_sources() == nodes_after
        assert _stored_keys(real_stack, canonical, {kept_id, gone_id}) == {
            f"{canonical}/{kept_id}.mp4"
        }
        assert [
            await redis.exists(f"{idempotency.DONE_KEY_PREFIX}{sha}")
            for sha in (first["sha"], kept["sha"])
        ] == [0, 1]

        again = await http_client.delete(
            f"/ingestion/items/{gone_id}", params={"tenant_id": TENANT_ID}
        )
        assert (again.status_code, again.json()) == (
            404,
            {"detail": f"Tenant {canonical} stores no item {gone_id}."},
        )
        malformed = await http_client.delete(
            "/ingestion/items/not-a-sha", params={"tenant_id": TENANT_ID}
        )
        assert malformed.status_code == 422

        # Another tenant naming the kept item's id reaches nothing of it.
        other = f"{OTHER_TENANT_ID}:{OTHER_TENANT_ID}"
        await tenant_manager.create_tenant(
            CreateTenantRequest(tenant_id=OTHER_TENANT_ID, created_by="test")
        )
        try:
            foreign = await http_client.delete(
                f"/ingestion/items/{kept_id}", params={"tenant_id": OTHER_TENANT_ID}
            )
        finally:
            backend = tenant_manager.get_backend()
            for schema, doc_id in (
                ("tenant_metadata", other),
                ("organization_metadata", OTHER_TENANT_ID),
            ):
                backend.delete_metadata_document(schema=schema, doc_id=doc_id)
        assert (foreign.status_code, foreign.json()) == (
            404,
            {"detail": f"Tenant {other} stores no item {kept_id}."},
        )
        assert (
            _vespa_document_ids(port, PROFILE, TENANT_ID)
            == documents_before - gone_documents
        )

        second = await upload(upload_video_path)
        assert (
            second["existing"],
            second["state"],
            second["documents_fed"],
            second["video_id"],
            second["sha"],
        ) == (False, "complete", EXPECTED_CHUNKS, gone_id, first["sha"])
        assert second["ingest_id"] != first["ingest_id"]
        assert _vespa_document_ids(port, PROFILE, TENANT_ID) == documents_before

        # The id match is the item id or the item id and an underscore: a
        # regex-special id reaches neither the id it would match as a pattern
        # nor a longer id it begins.
        schema = f"{PROFILE}_{TENANT_ID}_{TENANT_ID}"
        planted = ["a.c", "a.c_seg_0", "abc_seg_0", "a.cd_seg_0"]
        for document_id in planted:
            requests.post(
                f"http://localhost:{port}/document/v1/content/{schema}/docid/"
                f"{document_id}",
                json={"fields": {}},
                timeout=15,
            ).raise_for_status()
        ingestion_backend = BackendRegistry.get_instance().get_ingestion_backend(
            "vespa",
            tenant_id=canonical,
            config_manager=upload_config_manager,
            schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
        )
        try:
            removed = ingestion_backend.delete_item_documents(PROFILE, "a.c")
            left = {
                requests.get(
                    f"http://localhost:{port}/document/v1/content/{schema}/docid/"
                    f"{document_id}",
                    timeout=15,
                ).status_code
                for document_id in ("abc_seg_0", "a.cd_seg_0")
            }
            gone = {
                requests.get(
                    f"http://localhost:{port}/document/v1/content/{schema}/docid/"
                    f"{document_id}",
                    timeout=15,
                ).status_code
                for document_id in ("a.c", "a.c_seg_0")
            }
        finally:
            for document_id in planted:
                requests.delete(
                    f"http://localhost:{port}/document/v1/content/{schema}/docid/"
                    f"{document_id}",
                    timeout=15,
                )
        assert (removed, left, gone) == (2, {200}, {404})

    @pytest.mark.requires_inference("gliner")
    @pytest.mark.requires_inference("vllm_omni_embed")
    @pytest.mark.asyncio
    async def test_edges_of_one_source_are_deleted_and_the_rest_stay(
        self, real_stack, http_client, graph_factory
    ):
        from cogniverse_agents.graph.graph_schema import Edge, ExtractionResult

        canonical = f"{TENANT_ID}:{TENANT_ID}"
        manager = await asyncio.to_thread(
            graph_factory.get_graph_manager, canonical, True
        )
        gone_source, kept_source = os.urandom(32).hex(), os.urandom(32).hex()

        def edges_of(source: str, count: int) -> list:
            return [
                Edge(
                    tenant_id=canonical,
                    source=f"alpha {source[:8]}",
                    target=f"beta {source[:8]}",
                    relation="next_to",
                    evidence_span="alpha stands next to beta",
                    segment_id=f"{source}_seg_{index}",
                    ts_start=float(index),
                    ts_end=float(index + 1),
                    modality="video",
                    source_doc_id=source,
                )
                for index in range(count)
            ]

        gone_edges, kept_edges = edges_of(gone_source, 3), edges_of(kept_source, 2)
        for source, batch in ((gone_source, gone_edges), (kept_source, kept_edges)):
            await asyncio.to_thread(
                manager.upsert, ExtractionResult(source_doc_id=source, edges=batch)
            )

        def listed(source: str) -> set:
            return {
                hit["doc_id"]
                for hit in manager._visit("edge", top_k=400, source_doc_id=source)
            }

        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and (
            len(listed(gone_source)),
            len(listed(kept_source)),
        ) != (3, 2):
            await asyncio.sleep(1)
        assert listed(gone_source) == {edge.doc_id for edge in gone_edges}

        removed = await asyncio.to_thread(manager.delete_edges_from, gone_source)

        assert removed == 3
        assert listed(gone_source) == set()
        assert listed(kept_source) == {edge.doc_id for edge in kept_edges}
        assert await asyncio.to_thread(manager.delete_edges_from, gone_source) == 0

    @pytest.mark.asyncio
    async def test_an_item_being_ingested_is_refused_and_left_whole(
        self, real_stack, http_client
    ):
        from cogniverse_runtime.ingestion_worker import idempotency

        content = b"in-flight-" + os.urandom(16)
        item_id = hashlib.sha256(content).hexdigest()
        canonical = f"{TENANT_ID}:{TENANT_ID}"
        queued = await http_client.post(
            "/ingestion/upload",
            files={"file": ("queued.mp4", io.BytesIO(content), "video/mp4")},
            data={"profile": PROFILE, "backend": "vespa", "tenant_id": TENANT_ID},
        )
        assert queued.status_code == 200, queued.text
        ingest = queued.json()

        refused = await http_client.delete(
            f"/ingestion/items/{item_id}", params={"tenant_id": TENANT_ID}
        )

        assert (refused.status_code, refused.json()) == (
            409,
            {
                "detail": {
                    "error": "item_ingest_in_flight",
                    "message": f"Item {item_id} of tenant {canonical} is being "
                    "ingested; delete it once the ingest has finished.",
                    "ingest_ids": [ingest["ingest_id"]],
                }
            },
        )
        assert _stored_keys(real_stack, canonical, {item_id}) == {
            f"{canonical}/{item_id}.mp4"
        }
        assert (
            await real_stack["redis"].get(
                f"{idempotency.INFLIGHT_KEY_PREFIX}{ingest['sha']}"
            )
            == ingest["ingest_id"]
        )

    @pytest.mark.requires_inference("gliner")
    @pytest.mark.requires_inference("vllm_omni_embed")
    @pytest.mark.asyncio
    async def test_a_failed_store_stops_the_delete_and_a_repeat_finishes_it(
        self, real_stack, graph_stub_worker, http_client, graph_factory, monkeypatch
    ):
        from cogniverse_runtime.ingestion_worker import idempotency

        canonical = f"{TENANT_ID}:{TENANT_ID}"
        item = await _upload_stub_item(http_client, "fault.mp4")
        url = f"/ingestion/items/{item['item_id']}"
        done_key = f"{idempotency.DONE_KEY_PREFIX}{item['sha']}"
        nothing = {"documents": {}, **_NO_GRAPH, "markers": 0, "objects": 0}

        def state() -> tuple:
            return _stored_keys(real_stack, canonical, {item["item_id"]})

        # Object store unreachable: nothing is removed.
        live_endpoint = os.environ["MINIO_ENDPOINT"]
        monkeypatch.setenv("MINIO_ENDPOINT", "http://127.0.0.1:1")
        store_down = await http_client.delete(url, params={"tenant_id": TENANT_ID})
        monkeypatch.setenv("MINIO_ENDPOINT", live_endpoint)
        detail = store_down.json()["detail"]
        assert (
            store_down.status_code,
            detail["error"],
            detail["step"],
            detail["removed"],
        ) == (503, "item_delete_incomplete", "list_objects", nothing)
        assert (state(), await real_stack["redis"].exists(done_key)) == (
            {item["key"]},
            1,
        )

        # Graph unavailable: the steps after it have not run.
        with monkeypatch.context() as patch:
            patch.setattr(graph_factory, "_graph_manager_factory", None)
            graph_down = await http_client.delete(url, params={"tenant_id": TENANT_ID})
        detail = graph_down.json()["detail"]
        assert (
            graph_down.status_code,
            detail["error"],
            detail["step"],
            detail["removed"],
        ) == (503, "item_delete_incomplete", "graph_edges", nothing)
        assert (state(), await real_stack["redis"].exists(done_key)) == (
            {item["key"]},
            1,
        )

        repeat = await http_client.delete(url, params={"tenant_id": TENANT_ID})
        assert (repeat.status_code, repeat.json()) == (
            200,
            {
                "tenant_id": canonical,
                "item_id": item["item_id"],
                "documents": {},
                **_NO_GRAPH,
                "markers": 1,
                "objects": 1,
            },
        )
        assert (state(), await real_stack["redis"].exists(done_key)) == (set(), 0)

    @pytest.mark.requires_inference("gliner")
    @pytest.mark.requires_inference("vllm_omni_embed")
    @pytest.mark.asyncio
    async def test_a_deleted_item_leaves_no_mention_on_a_node_another_item_names(
        self, real_stack, graph_stub_worker, http_client, graph_factory, monkeypatch
    ):
        canonical = f"{TENANT_ID}:{TENANT_ID}"
        port = real_stack["vespa_http_port"]
        seeded = await _two_items_naming_one_entity(
            http_client, graph_factory, monkeypatch
        )
        gone, kept, names = seeded["gone"], seeded["kept"], seeded["names"]
        assert [_node_mention_sources(port, names[n]) for n in names] == [
            [gone["item_id"], kept["item_id"]],
            [gone["item_id"]],
            [kept["item_id"]],
        ]

        deleted = await http_client.delete(
            f"/ingestion/items/{gone['item_id']}", params={"tenant_id": TENANT_ID}
        )

        assert deleted.status_code == 200, deleted.text
        assert [_node_mention_sources(port, names[n]) for n in names] == [
            [kept["item_id"]],
            None,
            [kept["item_id"]],
        ]
        assert deleted.json() == {
            "tenant_id": canonical,
            "item_id": gone["item_id"],
            "documents": {},
            "graph_edges": 1,
            "graph_mentions": 2,
            "graph_nodes": 1,
            "markers": 1,
            "objects": 1,
        }
        assert [
            len(seeded["manager"]._visit("edge", top_k=400, source_doc_id=source))
            for source in (gone["item_id"], kept["item_id"])
        ] == [0, 1]

    @pytest.mark.requires_inference("gliner")
    @pytest.mark.requires_inference("vllm_omni_embed")
    @pytest.mark.asyncio
    async def test_a_graph_failing_at_the_mentions_stops_the_delete_and_a_repeat_ends_it(
        self, real_stack, graph_stub_worker, http_client, graph_factory, monkeypatch
    ):
        from cogniverse_runtime.ingestion_worker import idempotency

        canonical = f"{TENANT_ID}:{TENANT_ID}"
        port = real_stack["vespa_http_port"]
        seeded = await _two_items_naming_one_entity(
            http_client, graph_factory, monkeypatch
        )
        gone, kept, names = seeded["gone"], seeded["kept"], seeded["names"]
        url = f"/ingestion/items/{gone['item_id']}"
        done_key = f"{idempotency.DONE_KEY_PREFIX}{gone['sha']}"
        backend_type = type(seeded["manager"].backend_resolver())

        def unreadable(self, *args, **kwargs):
            raise ConnectionError("graph store went away")

        with monkeypatch.context() as patch:
            patch.setattr(backend_type, "iter_documents_matching", unreadable)
            stopped = await http_client.delete(url, params={"tenant_id": TENANT_ID})

        detail = stopped.json()["detail"]
        assert (
            stopped.status_code,
            detail["error"],
            detail["step"],
            detail["removed"],
        ) == (
            503,
            "item_delete_incomplete",
            "graph_mentions",
            {
                "documents": {},
                "graph_edges": 1,
                "graph_mentions": 0,
                "graph_nodes": 0,
                "markers": 0,
                "objects": 0,
            },
        )
        assert [_node_mention_sources(port, names[n]) for n in names] == [
            [gone["item_id"], kept["item_id"]],
            [gone["item_id"]],
            [kept["item_id"]],
        ]
        assert (
            _stored_keys(real_stack, canonical, {gone["item_id"]}),
            await real_stack["redis"].exists(done_key),
        ) == ({gone["key"]}, 1)

        repeat = await http_client.delete(url, params={"tenant_id": TENANT_ID})

        assert (repeat.status_code, repeat.json()) == (
            200,
            {
                "tenant_id": canonical,
                "item_id": gone["item_id"],
                "documents": {},
                "graph_edges": 0,
                "graph_mentions": 2,
                "graph_nodes": 1,
                "markers": 1,
                "objects": 1,
            },
        )
        assert [_node_mention_sources(port, names[n]) for n in names] == [
            [kept["item_id"]],
            None,
            [kept["item_id"]],
        ]
        assert (
            _stored_keys(real_stack, canonical, {gone["item_id"]}),
            await real_stack["redis"].exists(done_key),
        ) == (set(), 0)

    @pytest.mark.requires_inference("gliner")
    @pytest.mark.requires_inference("vllm_omni_embed")
    @pytest.mark.asyncio
    async def test_concurrent_deletes_of_one_item_remove_it_once(
        self, real_stack, graph_stub_worker, http_client, graph_factory
    ):
        from cogniverse_runtime.ingestion_worker import idempotency

        canonical = f"{TENANT_ID}:{TENANT_ID}"
        gone = await _upload_stub_item(http_client, "gone.mp4")
        kept = await _upload_stub_item(http_client, "kept.mp4")
        start = asyncio.Barrier(8)

        async def delete() -> httpx.Response:
            await start.wait()
            return await http_client.delete(
                f"/ingestion/items/{gone['item_id']}", params={"tenant_id": TENANT_ID}
            )

        answers = await asyncio.gather(*(delete() for _ in range(8)))

        assert {answer.status_code for answer in answers} - {200, 404} == set()
        assert (
            sum(
                answer.json()["markers"]
                for answer in answers
                if answer.status_code == 200
            )
            == 1
        )
        assert _stored_keys(
            real_stack, canonical, {gone["item_id"], kept["item_id"]}
        ) == {kept["key"]}
        assert [
            await real_stack["redis"].exists(f"{idempotency.DONE_KEY_PREFIX}{sha}")
            for sha in (gone["sha"], kept["sha"])
        ] == [0, 1]
