"""``POST /ingestion/reindex`` on a real object store and a real queue.

The route reads a tenant's stored uploads from a test-owned MinIO and enqueues
each under the tenant's default profiles on a test-owned Redis. No worker
runs: what is asserted is exactly which ingests were queued, for which stored
object and profile, and that a second call queues nothing new.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import socket
import uuid
from pathlib import Path

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from redis.asyncio import Redis

from cogniverse_core import redis_client as redis_client_mod
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import SystemConfig
from cogniverse_runtime.ingestion_worker import minio_client
from cogniverse_runtime.routers import ingestion as ingestion_router
from cogniverse_runtime.task_events import TaskEventStore
from tests.utils.memory_store import InMemoryConfigStore

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

REPO = Path(__file__).resolve().parents[3]
SHIPPED_DEFAULTS = json.loads((REPO / "configs" / "config.json").read_text())[
    "backend"
]["default_profiles"]
DOCUMENT_PROFILES = [
    SHIPPED_DEFAULTS["document"]["profile"],
    *SHIPPED_DEFAULTS["document"]["beside"],
]
AUDIO_PROFILE = SHIPPED_DEFAULTS["audio"]["profile"]
# file name -> bytes, per tenant
UPLOADS = {
    "guide.pdf": b"%PDF-1.4 guide",
    "notes.md": b"# Notes\n\nplain text",
    "rain.wav": b"RIFF rain",
}
OTHER_UPLOADS = {"ledger.pdf": b"%PDF-1.4 ledger"}


def _sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


@pytest.fixture(scope="module")
def store(minio_instance):
    """The module's bucket on the test-owned MinIO, as the runtime's object
    store."""
    bucket = f"reindex-{uuid.uuid4().hex[:8]}"
    minio_instance.boto3_client().create_bucket(Bucket=bucket)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MINIO_ENDPOINT", minio_instance.endpoint)
        patch.setenv("MINIO_ACCESS_KEY", minio_instance.access_key)
        patch.setenv("MINIO_SECRET_KEY", minio_instance.secret_key)
        patch.setenv("MINIO_DEFAULT_BUCKET", bucket)
        yield bucket


def _stored(tenant: str, uploads: dict[str, bytes]) -> dict[str, str]:
    """Store ``uploads`` for ``tenant`` as the upload route does; name -> URL.
    A keyframe-like object deeper under the tenant is stored beside them."""
    urls = {
        name: minio_client.upload_bytes(content, tenant_id=tenant, filename=name)
        for name, content in uploads.items()
    }
    client = minio_client._client()
    client.put_object(
        Bucket=minio_client._default_bucket(),
        Key=f"{tenant}/keyframes/{'0' * 64}/frame_0001.png",
        Body=b"png",
    )
    return urls


@pytest.fixture
def runtime(store, shared_state_redis_url, monkeypatch):
    """The ingestion router on the real store and queue, with two tenants'
    uploads in place."""
    suffix = uuid.uuid4().hex[:8]
    tenants = {"own": f"reindex{suffix}:unit", "other": f"reindexother{suffix}:unit"}
    urls = {
        "own": _stored(tenants["own"], UPLOADS),
        "other": _stored(tenants["other"], OTHER_UPLOADS),
    }
    config_store = InMemoryConfigStore()
    config_store.initialize()
    config_manager = ConfigManager(store=config_store)
    config_manager.set_system_config(
        SystemConfig(
            redis_url=shared_state_redis_url,
            minio_endpoint="http://object-store",
        )
    )
    redis = Redis.from_url(shared_state_redis_url, decode_responses=True)
    prefix = f"test:task-events:{uuid.uuid4().hex}"
    monkeypatch.setattr(
        ingestion_router,
        "_task_event_store",
        TaskEventStore(
            redis, key_prefix=prefix, ingestion_stream_prefix=f"{prefix}:ingest:"
        ),
    )

    async def tenant_is_registered(_tenant_id: str) -> None:
        return None

    monkeypatch.setattr(ingestion_router, "assert_tenant_exists", tenant_is_registered)
    app = FastAPI()
    app.include_router(ingestion_router.router, prefix="/ingestion")
    app.dependency_overrides[ingestion_router.get_config_manager_dependency] = lambda: (
        config_manager
    )
    return {"app": app, "tenants": tenants, "urls": urls}


@pytest_asyncio.fixture(autouse=True)
async def _own_redis_client():
    """The process's Redis client is bound to the loop that opened it; each
    test opens its own and closes it."""
    await redis_client_mod.close_redis()
    yield
    await redis_client_mod.close_redis()


async def _reindex(
    runtime, tenant: str, content_type: str, **options
) -> httpx.Response:
    transport = httpx.ASGITransport(app=runtime["app"])
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.post(
            "/ingestion/reindex",
            json={"tenant_id": tenant, "content_type": content_type, **options},
        )


def _ingest_ids(body: dict) -> list[str]:
    return sorted(i["ingest_id"] for item in body["items"] for i in item["ingests"])


def _queued(body: dict) -> list[tuple]:
    """``(file, source URL, profile, existing, state)`` of every ingest."""
    return sorted(
        (
            item["filename"],
            item["source_url"],
            ingest["profile"],
            ingest["existing"],
            ingest["state"],
        )
        for item in body["items"]
        for ingest in item["ingests"]
    )


@pytest.mark.asyncio
async def test_documents_are_queued_under_each_default_profile_that_reads_them(
    runtime,
):
    """The PDF goes to the page profile and the text profile; the Markdown file
    only to the text profile; the audio file and the keyframe are left alone."""
    tenant, urls = runtime["tenants"]["own"], runtime["urls"]["own"]

    response = await _reindex(runtime, tenant, "document")

    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["tenant_id"], body["content_type"]) == (tenant, "document")
    assert _queued(body) == sorted(
        [
            *(
                ("guide.pdf", urls["guide.pdf"], profile, False, "queued")
                for profile in DOCUMENT_PROFILES
            ),
            ("notes.md", urls["notes.md"], DOCUMENT_PROFILES[1], False, "queued"),
        ]
    )
    assert body["unreadable"] == []
    assert len({i["ingest_id"] for item in body["items"] for i in item["ingests"]}) == 3


@pytest.mark.asyncio
async def test_a_second_run_queues_nothing_new(runtime):
    tenant = runtime["tenants"]["own"]

    first = (await _reindex(runtime, tenant, "document")).json()
    second = (await _reindex(runtime, tenant, "document")).json()

    assert [row[3] for row in _queued(first)] == [False, False, False]
    assert [row[3] for row in _queued(second)] == [True, True, True]
    assert _ingest_ids(second) == _ingest_ids(first)


@pytest.mark.asyncio
async def test_a_named_profile_queues_the_uploads_it_reads_under_it_alone(runtime):
    """Under the page profile the PDF is queued once and the Markdown file is
    listed as unreadable; the text profile's ingests stay unqueued."""
    tenant, urls = runtime["tenants"]["own"], runtime["urls"]["own"]
    page_profile, text_profile = DOCUMENT_PROFILES

    pages = (await _reindex(runtime, tenant, "document", profile=page_profile)).json()
    texts = (await _reindex(runtime, tenant, "document", profile=text_profile)).json()

    assert _queued(pages) == [
        ("guide.pdf", urls["guide.pdf"], page_profile, False, "queued")
    ]
    assert pages["unreadable"] == [
        {
            "source_url": urls["notes.md"],
            "filename": "notes.md",
            "reason": (
                f"notes.md is a .md file; profile '{page_profile}' ingests "
                "PDF files (.pdf)."
            ),
        }
    ]
    assert _queued(texts) == [
        ("guide.pdf", urls["guide.pdf"], text_profile, False, "queued"),
        ("notes.md", urls["notes.md"], text_profile, False, "queued"),
    ]
    assert texts["unreadable"] == []


@pytest.mark.asyncio
async def test_a_named_profile_that_is_not_configured_queues_nothing(runtime):
    redis = await redis_client_mod.get_redis(
        runtime["app"]
        .dependency_overrides[ingestion_router.get_config_manager_dependency]()
        .get_system_config()
        .redis_url
    )
    keys_before = sorted(await redis.keys("*"))

    response = await _reindex(
        runtime, runtime["tenants"]["own"], "document", profile="document_missing"
    )

    assert (response.status_code, response.json()) == (
        422,
        {"detail": "profile must name a configured profile with usable strategies"},
    )
    assert sorted(await redis.keys("*")) == keys_before


@pytest.mark.asyncio
async def test_another_content_type_queues_only_its_own_uploads(runtime):
    tenant, urls = runtime["tenants"]["own"], runtime["urls"]["own"]

    body = (await _reindex(runtime, tenant, "audio")).json()

    assert _queued(body) == [
        ("rain.wav", urls["rain.wav"], AUDIO_PROFILE, False, "queued")
    ]


@pytest.mark.asyncio
async def test_tenants_reindexed_together_each_queue_only_their_own_uploads(runtime):
    tenants, urls = runtime["tenants"], runtime["urls"]

    own, other = await asyncio.gather(
        _reindex(runtime, tenants["own"], "document"),
        _reindex(runtime, tenants["other"], "document"),
    )

    assert sorted({row[0] for row in _queued(own.json())}) == ["guide.pdf", "notes.md"]
    assert _queued(other.json()) == sorted(
        ("ledger.pdf", urls["other"]["ledger.pdf"], profile, False, "queued")
        for profile in DOCUMENT_PROFILES
    )


@pytest.mark.asyncio
async def test_a_content_type_with_no_default_profile_is_refused(runtime):
    response = await _reindex(runtime, runtime["tenants"]["own"], "spreadsheet")

    assert (response.status_code, response.json()) == (
        400,
        {
            "detail": (
                "content_type 'spreadsheet' is not one an upload has: "
                "['audio', 'code', 'document', 'image', 'video']"
            )
        },
    )


@pytest.mark.asyncio
async def test_a_down_object_store_fails_the_run_and_queues_nothing(
    runtime, monkeypatch
):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{probe.getsockname()[1]}"
    monkeypatch.setenv("MINIO_ENDPOINT", dead)
    redis = await redis_client_mod.get_redis(
        runtime["app"]
        .dependency_overrides[ingestion_router.get_config_manager_dependency]()
        .get_system_config()
        .redis_url
    )
    keys_before = sorted(await redis.keys("*"))

    response = await _reindex(runtime, runtime["tenants"]["own"], "document")

    assert response.status_code == 503, response.text
    assert response.json()["detail"]["error"] == "object_store_unavailable"
    assert sorted(await redis.keys("*")) == keys_before
