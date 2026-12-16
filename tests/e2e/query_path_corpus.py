"""The query-path test corpus as two tenants on the cluster.

``qp:mixed`` holds every source; ``qp:notes`` holds the markdown notes and
nothing else. Both are seeded through the application's own write paths and
are left in place between runs: an upload is addressed by its bytes, so a
second seeding is an echo. Tests refer to items by manifest name and read
the item id from the map ``seed`` returns.
"""

from __future__ import annotations

import base64
import contextlib
import json
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import httpx

from cogniverse_runtime.ingestion_worker.queue import TERMINAL_STATUS_STATES
from tests.e2e.cluster import KUBECTL_CONTEXT, RUNTIME
from tests.e2e.query_path_media import DATA_DIR, cache_files, sha256_of

TENANT_MIXED = "qp:mixed"
TENANT_NOTES = "qp:notes"
CONFIG_PATH = Path(__file__).parents[2] / "configs" / "config.json"
NAMESPACE = "cogniverse"
MINIO_SERVICE = "svc/cogniverse-minio"
MINIO_SECRET = "cogniverse-minio"
CHART_VALUES = Path(__file__).parents[2] / "charts" / "cogniverse" / "values.yaml"
UPLOAD_TERMINAL_STATES = ("complete", "failed")
# Claim extraction spends 60-90 s of LM time per segment and runs after the
# item is fed, so the largest note stays "running" for most of an hour.
SEED_TIMEOUT_S = 6 * 3600.0

MEDIA_TYPES = {
    ".mp4": "video/mp4",
    ".mkv": "video/x-matroska",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".pdf": "application/pdf",
    ".md": "text/markdown",
    ".py": "text/x-python",
}


class CorpusSeedingFailed(Exception):
    """An item did not reach the tenant; names the item and what the
    application answered."""


@dataclass(frozen=True)
class CorpusItem:
    name: str
    source: str
    profile: str
    path: Path
    upload_name: str

    @property
    def item_id(self) -> str:
        return sha256_of(self.path)


def source_profiles(config: dict[str, Any]) -> dict[str, str]:
    """The profile each ingested source is uploaded under: the configured
    default for the modality, otherwise the first profile of that type; the
    text profile for documents."""
    backend = config["backend"]
    profiles = backend["profiles"]
    defaults = backend.get("default_profiles", {})

    def first(kind: str, schema: str | None = None) -> str:
        for name, profile in profiles.items():
            if profile.get("type") == kind and schema in (
                None,
                profile.get("schema_name"),
            ):
                return name
        raise KeyError(f"no {kind} profile in {CONFIG_PATH}")

    return {
        "video": defaults.get("video", {}).get("profile") or first("video"),
        "audio": defaults.get("audio", {}).get("profile") or first("audio"),
        "image": defaults.get("image", {}).get("profile") or first("image"),
        "document": first("document", "document_text"),
        "code": first("code"),
    }


def tenant_base_schemas(config: dict[str, Any], sources: tuple[str, ...]) -> list[str]:
    profiles = config["backend"]["profiles"]
    chosen = source_profiles(config)
    return [profiles[chosen[source]]["schema_name"] for source in sources]


def corpus_items(
    manifest: dict[str, Any], media: dict[str, Path], config: dict[str, Any]
) -> dict[str, list[CorpusItem]]:
    """Tenant -> the items uploaded to it. ``media`` maps a media item's
    name to its local file."""
    profile = source_profiles(config)

    def item(entry: dict[str, Any], source: str, path: Path, upload_name: str):
        return CorpusItem(entry["name"], source, profile[source], path, upload_name)

    notes = [
        item(n, "document", DATA_DIR / n["file"], Path(n["file"]).name)
        for n in manifest["notes"]
    ]
    mixed = [
        item(e, source, media[e["name"]], e["file"])
        for source, key in (
            ("video", "videos"),
            ("image", "images"),
            ("audio", "audio"),
        )
        for e in manifest[key]
    ]
    mixed += [
        item(c, "code", DATA_DIR / c["file"], c["name"]) for c in manifest["code"]
    ]
    mixed += [
        item(p, "document", media[p["name"]], p["file"]) for p in manifest["pdfs"]
    ]
    return {TENANT_MIXED: mixed + notes, TENANT_NOTES: notes}


def ensure_tenant(
    client: httpx.Client, tenant_id: str, base_schemas: list[str]
) -> None:
    response = client.post(
        "/admin/tenants",
        json={
            "tenant_id": tenant_id,
            "created_by": "query-path-corpus",
            "base_schemas": base_schemas,
        },
        timeout=900.0,
    )
    if response.status_code not in (200, 201, 409):
        raise CorpusSeedingFailed(
            f"tenant {tenant_id}: POST /admin/tenants answered "
            f"{response.status_code} {response.text[:400]}"
        )


def ensure_image_descriptions(
    client: httpx.Client, tenant_id: str, config: dict[str, Any]
) -> None:
    """Give ``tenant_id`` its own copy of the shipped image profile with the
    description step switched on, so each image it uploads is stored with a
    description."""
    name = source_profiles(config)["image"]
    shipped = config["backend"]["profiles"][name]
    described = {**shipped["pipeline_config"], "generate_descriptions": True}
    held = client.get(
        f"/admin/profiles/{name}", params={"tenant_id": tenant_id}, timeout=60.0
    )
    if held.status_code == 200:
        if held.json()["pipeline_config"] == described:
            return
        response = client.put(
            f"/admin/profiles/{name}",
            json={"tenant_id": tenant_id, "pipeline_config": described},
            timeout=300.0,
        )
    elif held.status_code == 404:
        response = client.post(
            "/admin/profiles",
            json={
                "profile_name": name,
                "tenant_id": tenant_id,
                "type": shipped["type"],
                "description": shipped["description"],
                "schema_name": shipped["schema_name"],
                "embedding_model": shipped["embedding_model"],
                "pipeline_config": described,
                "strategies": shipped["strategies"],
                "embedding_type": shipped["embedding_type"],
                "model_loader": shipped["model_loader"],
                "schema_config": shipped["schema_config"],
                "extra_config": {
                    "inference_services": shipped["inference_services"],
                    "model_config": shipped["model_config"],
                    "default_ranking": shipped["default_ranking"],
                },
                "deploy_schema": False,
            },
            timeout=300.0,
        )
    else:
        response = held
    if response.status_code not in (200, 201):
        raise CorpusSeedingFailed(
            f"tenant {tenant_id}: image profile {name} answered "
            f"{response.status_code} {response.text[:400]}"
        )


def upload(client: httpx.Client, tenant_id: str, item: CorpusItem) -> dict[str, Any]:
    """Submit ``item``; returns the application's answer. The answer's
    ``source_url`` must carry the item's sha256, which is its id."""
    suffix = Path(item.upload_name).suffix
    deadline = time.monotonic() + SEED_TIMEOUT_S
    while True:
        with item.path.open("rb") as handle:
            response = client.post(
                "/ingestion/upload",
                files={"file": (item.upload_name, handle, MEDIA_TYPES[suffix])},
                data={"profile": item.profile, "tenant_id": tenant_id},
                timeout=300.0,
            )
        # The tenant's in-flight ingestion limit answers 429 until a running
        # job completes.
        if response.status_code != 429 or time.monotonic() >= deadline:
            break
        time.sleep(15.0)
    if response.status_code != 200:
        raise CorpusSeedingFailed(
            f"{tenant_id} {item.name}: upload answered "
            f"{response.status_code} {response.text[:400]}"
        )
    answer = response.json()
    stored = Path(answer["source_url"]).stem
    if stored != item.item_id:
        raise CorpusSeedingFailed(
            f"{tenant_id} {item.name}: stored as {stored}, expected {item.item_id}"
        )
    return answer


def wait_for_uploads(
    client: httpx.Client, pending: dict[str, str], timeout_s: float = SEED_TIMEOUT_S
) -> None:
    """Block until every ingest in ``pending`` (label -> ingest id) is
    complete; raises on the first that ends in any other state or when
    ``timeout_s`` lapses."""
    deadline = time.monotonic() + timeout_s
    waiting = dict(pending)
    while waiting:
        for label, ingest_id in sorted(waiting.items()):
            response = client.get(f"/ingestion/{ingest_id}/status", timeout=30.0)
            if response.status_code != 200:
                raise CorpusSeedingFailed(
                    f"{label}: status of {ingest_id} answered "
                    f"{response.status_code} {response.text[:300]}"
                )
            payload = response.json()
            if payload["state"] == "complete":
                del waiting[label]
            elif payload["state"] in TERMINAL_STATUS_STATES:
                raise CorpusSeedingFailed(
                    f"{label}: ended {payload['state']}: {payload.get('latest')}"
                )
        if waiting and time.monotonic() >= deadline:
            raise CorpusSeedingFailed(
                f"not complete after {timeout_s:.0f}s: {sorted(waiting)}"
            )
        if waiting:
            time.sleep(10.0)


def wiki_page_id(
    client: httpx.Client, tenant_id: str, page: dict[str, str]
) -> str | None:
    """The id of the saved session page holding exactly ``page``'s answer."""
    response = client.post(
        "/wiki/search",
        json={"query": page["answer"], "tenant_id": tenant_id, "top_k": 20},
        timeout=120.0,
    )
    if response.status_code != 200:
        raise CorpusSeedingFailed(
            f"{tenant_id} {page['name']}: /wiki/search answered "
            f"{response.status_code} {response.text[:300]}"
        )
    matches = [
        row["doc_id"]
        for row in response.json()["results"]
        if row["content"] == page["answer"] and row["page_type"] == "session"
    ]
    if len(matches) > 1:
        raise CorpusSeedingFailed(
            f"{tenant_id} {page['name']}: saved {len(matches)} times: {matches}"
        )
    return matches[0] if matches else None


def ensure_wiki_page(client: httpx.Client, tenant_id: str, page: dict[str, str]) -> str:
    existing = wiki_page_id(client, tenant_id, page)
    if existing is not None:
        return existing
    response = client.post(
        "/wiki/save",
        json={
            "query": page["query"],
            "response": {"answer": page["answer"]},
            "entities": [],
            "agent_name": "summarizer_agent",
            "tenant_id": tenant_id,
        },
        timeout=300.0,
    )
    if response.status_code != 200:
        raise CorpusSeedingFailed(
            f"{tenant_id} {page['name']}: /wiki/save answered "
            f"{response.status_code} {response.text[:300]}"
        )
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        saved = wiki_page_id(client, tenant_id, page)
        if saved is not None:
            return saved
        time.sleep(2.0)
    raise CorpusSeedingFailed(f"{tenant_id} {page['name']}: saved page not searchable")


def seed(
    manifest: dict[str, Any], media: dict[str, Path], *, wait: bool = True
) -> dict[str, dict[str, Any]]:
    """Seed both tenants. Returns tenant -> item name -> ``{"id", "source",
    "profile", "existing"}``; a wiki page's id is its saved page's doc id."""
    config = json.loads(CONFIG_PATH.read_text())
    seeded: dict[str, dict[str, Any]] = {TENANT_MIXED: {}, TENANT_NOTES: {}}
    pending: dict[str, str] = {}
    with httpx.Client(base_url=RUNTIME) as client:
        ensure_tenant(
            client,
            TENANT_MIXED,
            tenant_base_schemas(config, ("video", "image", "audio", "document", "code"))
            + ["wiki_pages"],
        )
        ensure_image_descriptions(client, TENANT_MIXED, config)
        ensure_tenant(client, TENANT_NOTES, tenant_base_schemas(config, ("document",)))
        for tenant_id, items in corpus_items(manifest, media, config).items():
            for item in items:
                answer = upload(client, tenant_id, item)
                seeded[tenant_id][item.name] = {
                    "id": item.item_id,
                    "source": item.source,
                    "profile": item.profile,
                    "existing": answer["existing"],
                }
                pending[f"{tenant_id} {item.name}"] = answer["ingest_id"]
        for page in manifest["wiki"]:
            seeded[TENANT_MIXED][page["name"]] = {
                "id": ensure_wiki_page(client, TENANT_MIXED, page),
                "source": "wiki",
                "profile": "wiki_semantic",
                "existing": True,
            }
        if wait:
            wait_for_uploads(client, pending)
    return seeded


def mirror_bucket() -> str:
    """The bucket the chart publishes shared, non-tenant artefacts to."""
    import yaml

    return yaml.safe_load(CHART_VALUES.read_text())["minio"]["adapterBucket"]


def _kubectl(*args: str) -> str:
    return subprocess.run(
        ["kubectl", "--context", KUBECTL_CONTEXT, "-n", NAMESPACE, *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout


@contextlib.contextmanager
def mirror_store() -> Iterator[tuple[Any, str]]:
    """``(s3 client, bucket)`` for the cluster's object store, reached over a
    port-forward for the life of the block."""
    import boto3

    secret = json.loads(_kubectl("get", "secret", MINIO_SECRET, "-o", "json"))["data"]
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    forward = subprocess.Popen(
        [
            "kubectl",
            "--context",
            KUBECTL_CONTEXT,
            "-n",
            NAMESPACE,
            "port-forward",
            MINIO_SERVICE,
            f"{port}:9000",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 30.0
        while True:
            if forward.poll() is not None:
                raise ConnectionError(
                    f"port-forward to {MINIO_SERVICE} exited: {forward.stderr.read()}"
                )
            with socket.socket() as attempt:
                if attempt.connect_ex(("127.0.0.1", port)) == 0:
                    break
            if time.monotonic() >= deadline:
                raise ConnectionError(f"port-forward to {MINIO_SERVICE} never opened")
            time.sleep(0.2)
        yield (
            boto3.client(
                "s3",
                endpoint_url=f"http://127.0.0.1:{port}",
                aws_access_key_id=base64.b64decode(secret["rootUser"]).decode(),
                aws_secret_access_key=base64.b64decode(secret["rootPassword"]).decode(),
            ),
            mirror_bucket(),
        )
    finally:
        forward.terminate()
        forward.wait(timeout=10)


def local_media(manifest: dict[str, Any], cache: Path) -> dict[str, Path]:
    return {name: cache / file for name, file in cache_files(manifest).items()}
