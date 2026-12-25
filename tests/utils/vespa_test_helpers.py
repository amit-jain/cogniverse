"""Schema-deploy and content-feed helpers for the consolidated shared_vespa.

Tests that need a data schema (video_colpali, code_lateon, agent_memories,
etc.) tenant-scoped to themselves call into one of these helpers from a
fixture. The actual deploy goes through ``SchemaRegistry.deploy_schema``,
which handles tenant-name normalization and merge-with-existing-schemas
correctly — these helpers just wire it up to the shared_vespa endpoints.

End-of-test wipe is deliberately not provided here: tenant_ids derived
from ``tenant_helpers.py`` are unique per module, so schemas from two
different test modules don't collide. The shared_vespa container is torn
down at session end, taking everything with it.

If a specific test needs to assert on Vespa state after explicit wipe
(schema lifecycle tests do), call ``SchemaRegistry.delete_schema`` directly
rather than adding a wipe helper here that other tests would mis-use.
"""

from __future__ import annotations

import contextlib
import json
import re
import shutil
import socket
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, Iterator, List
from urllib.parse import parse_qs, urlsplit

from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import (
    BackendProfileConfig,
    SystemConfig,
)
from cogniverse_vespa.config.config_store import VespaConfigStore

if TYPE_CHECKING:
    from cogniverse_vespa.ingestion_client import VespaPyClient

_PROFILES_PATH = Path(__file__).resolve().parents[2] / "configs" / "config.json"
_SCHEMAS_DIR = _PROFILES_PATH.parent / "schemas"
_BACKEND = json.loads(_PROFILES_PATH.read_text())["backend"]
_PROFILES = _BACKEND["profiles"]

# The shipped profile that indexes document text, and what it needs.
TEXT_PROFILE = _BACKEND["default_profiles"]["document"]["beside"][0]
TEXT_SCHEMA = _PROFILES[TEXT_PROFILE]["schema_name"]
TEXT_SERVICE = _PROFILES[TEXT_PROFILE]["inference_services"]["embedding"]


def shipped_profile(
    *,
    profile_type: str,
    embedding_type: str,
    process_type: str | None = None,
    extract_keyframes: bool | None = None,
    model_loader: str | None = None,
    modalities: tuple[str, ...] | None = None,
) -> BackendProfileConfig:
    """Select one shipped profile by capabilities and resolve its base schema."""
    profiles = {
        name: BackendProfileConfig.from_dict(name, data)
        for name, data in json.loads(_PROFILES_PATH.read_text())["backend"][
            "profiles"
        ].items()
    }
    matches = {
        name: profile
        for name, profile in profiles.items()
        if profile.type == profile_type
        and profile.embedding_type == embedding_type
        and (process_type is None or profile.process_type == process_type)
        and (
            extract_keyframes is None
            or profile.pipeline_config.get("extract_keyframes") == extract_keyframes
        )
        and (model_loader is None or profile.model_loader == model_loader)
        and (
            modalities is None
            or tuple(profile.extra_config.get("modalities") or ()) == modalities
        )
    }
    if len(matches) != 1:
        criteria = {
            "profile_type": profile_type,
            "embedding_type": embedding_type,
            "process_type": process_type,
            "extract_keyframes": extract_keyframes,
            "model_loader": model_loader,
            "modalities": modalities,
        }
        raise ValueError(
            f"Expected exactly one shipped profile for {criteria}; "
            f"matched {sorted(matches)!r}"
        )
    profile = next(iter(matches.values()))
    schema = load_raw_schema_json(profile.schema_name)
    if schema["name"] != profile.schema_name:
        raise ValueError(
            f"Schema file for {profile.schema_name!r} declares {schema['name']!r}"
        )
    return profile


def make_config_manager(
    shared_vespa: Dict[str, Any],
    *,
    inference_service_urls: Dict[str, str] | None = None,
) -> ConfigManager:
    """Build a ConfigManager bound to the shared_vespa container.

    Sets ``SystemConfig.backend_url/backend_port`` so any code path that
    later resolves a Vespa endpoint via the manager points at the shared
    container, not at production defaults. ``inference_service_urls`` maps
    a profile's ``inference_services.embedding`` name onto the test-owned
    sidecar serving it, which is what search-side encoder resolution reads.
    """
    store = VespaConfigStore(
        backend_url="http://localhost",
        backend_port=shared_vespa["http_port"],
    )
    cm = ConfigManager(store=store)
    cm.set_system_config(
        SystemConfig(
            backend_url="http://localhost",
            backend_port=shared_vespa["http_port"],
            inference_service_urls=dict(inference_service_urls or {}),
        )
    )
    return cm


def make_ingestion_client(
    *,
    schema_name: str,
    http_port: int,
    schema_loader: FilesystemSchemaLoader,
    base_schema_name: str | None = None,
) -> "VespaPyClient":
    """A connected ``VespaPyClient`` for ``schema_name`` on the test Vespa.

    This is the client production's ``VespaBackend.ingest_documents()`` drives;
    building it directly skips the tenant-management wrapper while keeping the
    same ``process()`` + ``_feed_prepared_batch()`` path. ``base_schema_name``
    names the ``configs/schemas`` file behind a tenant-scoped ``schema_name``.
    """
    from cogniverse_vespa.ingestion_client import VespaPyClient

    client = VespaPyClient(
        config={
            "schema_name": schema_name,
            "base_schema_name": base_schema_name or schema_name,
            "url": "http://localhost",
            "port": http_port,
            "schema_loader": schema_loader,
        }
    )
    client.connect()
    return client


class IngestionBackendAdapter:
    """Adapts ``VespaPyClient`` to the ``ingest_documents()`` interface
    ``EmbeddingGeneratorImpl`` calls.

    ``VespaBackend.ingest_documents()`` does the same two steps internally:
    ``client.process(doc)`` then ``client._feed_prepared_batch()``.
    """

    def __init__(self, vespa_client):
        self._client = vespa_client

    def ingest_documents(self, documents, schema_name):
        prepared = [self._client.process(doc) for doc in documents]
        success, failed = self._client._feed_prepared_batch(prepared)
        return {
            "success_count": success,
            "failed_count": len(failed),
            "failed_documents": failed,
            "total_documents": len(documents),
        }


class RecordingFeeds(IngestionBackendAdapter):
    """Feeds through ``client`` and records each feed's document ids in
    order; feed number ``refused`` goes to ``unknown``, a client of a schema
    the live Vespa does not have, which refuses every document."""

    def __init__(self, client, unknown, refused: int | None = None):
        super().__init__(client)
        self._live = client
        self._unknown = unknown
        self._refused = refused
        self.batches: List[List[str]] = []

    def ingest_documents(self, documents, schema_name):
        self.batches.append([document.id for document in documents])
        refused = len(self.batches) == self._refused
        self._client = self._unknown if refused else self._live
        return super().ingest_documents(documents, schema_name)


def stored_document_ids(http_port: int, schema: str) -> set:
    """Every document id ``schema`` holds on the test Vespa, by visiting
    document/v1 to the end."""
    import httpx

    from cogniverse_vespa.ingestion_client import document_namespace

    ids, continuation = set(), None
    while True:
        params = {"wantedDocumentCount": 500, "fieldSet": "[id]"}
        if continuation:
            params["continuation"] = continuation
        response = httpx.get(
            f"http://localhost:{http_port}/document/v1/"
            f"{document_namespace(schema)}/{schema}/docid",
            params=params,
            timeout=30,
        )
        response.raise_for_status()
        body = response.json()
        ids |= {d["id"].rsplit("::", 1)[-1] for d in body.get("documents", [])}
        continuation = body.get("continuation")
        if not continuation:
            return ids


def answer_partially(body: Dict[str, Any], hidden: Callable[[Dict], bool]) -> None:
    """Turn a ``/search/`` answer into the one Vespa gives when half its
    documents were not searched: HTTP 200 and no ``root.errors``, the
    ``hidden`` hits gone from the hits and the total, coverage degraded."""
    root = body["root"]
    hits = root.pop("children", [])
    kept = [hit for hit in hits if not hidden(hit)]
    if kept:
        root["children"] = kept
    root["fields"]["totalCount"] -= len(hits) - len(kept)
    root["coverage"].update(
        coverage=50,
        full=False,
        resultsFull=0,
        degraded={
            "match-phase": False,
            "timeout": False,
            "adaptive-timeout": False,
            "non-ideal-state": True,
        },
    )


def feed_text_documents(
    *,
    backend_client,
    inference_url: str,
    documents: Iterable[Dict[str, str]],
    corpus_id: str,
    schema_name: str = TEXT_SCHEMA,
) -> Any:
    """Feed ``documents`` into ``schema_name`` with real served embeddings.

    Runs the production ``EmbeddingGeneratorImpl`` as the shipped text profile
    does, against the text embedder at ``inference_url``, and hands the
    Documents to ``backend_client``, which is
    either a ``VespaBackend`` or an ``IngestionBackendAdapter``. Each entry
    supplies ``id``, ``title`` and ``text``; the document id is the caller's,
    so re-feeding the same corpus overwrites in place rather than accumulating.
    """
    from cogniverse_runtime.ingestion.processors.embedding_generator.embedding_generator_impl import (  # noqa: E501
        EmbeddingGeneratorImpl,
    )

    generator = EmbeddingGeneratorImpl(
        config={
            **_PROFILES[TEXT_PROFILE],
            "schema_name": schema_name,
            "remote_inference_url": inference_url,
        },
        backend_client=backend_client,
    )
    segments: List[Dict[str, Any]] = [
        {
            "document_id": entry["id"],
            "extracted_text": f"{entry['title']}. {entry['text']}",
            "filename": entry["title"],
            "document_type": "txt",
            "path": f"/{corpus_id}/{entry['id']}.txt",
            "page_count": 1,
        }
        for entry in documents
    ]
    return generator.generate_embeddings(
        {"video_id": corpus_id, "document_files": segments},
        output_dir=Path("/tmp"),
    )


def deploy_tenant_schema(
    shared_vespa: Dict[str, Any],
    *,
    tenant_id: str,
    base_schema_name: str,
    config_manager: ConfigManager | None = None,
    force: bool = False,
) -> str:
    """Deploy ``base_schema_name`` for ``tenant_id`` against shared_vespa.

    Uses the canonical SchemaRegistry pathway so it co-deploys with any
    schemas already present (per the design of ``deploy_schema`` —
    collects existing + adds new + redeploys atomically). Returns the
    full tenant-scoped schema name (e.g. ``agent_memories_<tenant>``).

    ``force=True`` re-runs the merge-and-redeploy even when the schema is
    already registered; tests that assert the merge itself preserves peer
    tenants need the deploy to actually execute.
    """
    if config_manager is None:
        config_manager = make_config_manager(shared_vespa)

    schema_loader = FilesystemSchemaLoader(_SCHEMAS_DIR)
    backend_config = {
        "url": "http://localhost",
        "port": shared_vespa["http_port"],
        "config_port": shared_vespa["config_port"],
    }

    registry = BackendRegistry.get_instance()
    backend = registry.get_ingestion_backend(
        name="vespa",
        config={"backend": backend_config},
        config_manager=config_manager,
        schema_loader=schema_loader,
        tenant_id=tenant_id,
    )
    return backend.schema_registry.deploy_schema(
        tenant_id=tenant_id,
        base_schema_name=base_schema_name,
        force=force,
    )


def schema_full_name(base_schema_name: str, tenant_id: str) -> str:
    """The naming convention SchemaRegistry uses for tenant-scoped schemas.

    Mirrors ``schema_registry.py::deploy_schema`` exactly: it canonicalizes
    the tenant_id (``test`` → ``test:test``) before replacing colons with
    underscores, so a bare tenant id resolves to the same double-suffixed
    name deploy produces (``knowledge_graph_test`` → ``knowledge_graph_test_test``).
    Tests that need the deployed schema name without going through deploy
    (to construct a Vespa query/probe) use this so the rule lives in one place.
    """
    from cogniverse_core.common.tenant_utils import canonical_tenant_id

    return f"{base_schema_name}_{canonical_tenant_id(tenant_id).replace(':', '_')}"


def load_raw_schema_json(base_schema_name: str) -> Dict[str, Any]:
    """Read a base schema definition from configs/schemas/.

    Useful for tests that need to inspect the raw schema (field names,
    rank profiles) before or after deploy.
    """
    path = _SCHEMAS_DIR / f"{base_schema_name}_schema.json"
    if not path.exists():
        raise FileNotFoundError(
            f"No schema definition for base name {base_schema_name!r} at {path}"
        )
    return json.loads(path.read_text())


def schema_tensor_dim(base_schema_name: str, field_name: str) -> int:
    """The ``v[N]`` width declared for a tensor field in configs/schemas/.

    Tests that hand-feed documents size their vectors from this rather than
    a literal, so a model swap that changes the embedding width surfaces as
    a schema/encoder mismatch instead of a 400 from every feed.
    """
    schema = load_raw_schema_json(base_schema_name)
    for field in schema["document"]["fields"]:
        if field["name"] != field_name:
            continue
        match = re.search(r"v\[(\d+)\]", field["type"])
        if match is None:
            raise ValueError(
                f"{base_schema_name}.{field_name} is {field['type']!r}, "
                f"which declares no v[N] dimension"
            )
        return int(match.group(1))
    raise KeyError(f"{base_schema_name} has no field named {field_name!r}")


def schemas_with_budgets(root: Path, budgets: Dict[str, Dict[str, float]]) -> Path:
    """A copy of configs/schemas under ``root`` in which each rank profile
    named by ``budgets`` (schema, then ranking, to seconds) declares that time
    budget."""
    schemas = root / "schemas"
    shutil.copytree(
        _SCHEMAS_DIR, schemas, ignore=shutil.ignore_patterns("ranking_strategies.json")
    )
    for schema_name, rankings in budgets.items():
        path = schemas / f"{schema_name}_schema.json"
        schema = json.loads(path.read_text())
        for ranking, budget_s in rankings.items():
            [profile] = [p for p in schema["rank_profiles"] if p["name"] == ranking]
            profile["timeout"] = budget_s
        path.write_text(json.dumps(schema))
    return schemas


@contextlib.contextmanager
def serve_search_route(
    config_manager: ConfigManager,
    *,
    tenants: Iterable[str],
    schemas_dir: Path = _SCHEMAS_DIR,
) -> Iterator[str]:
    """Serve the runtime ``/search`` router over a real socket.

    The router reads ``config_manager`` and the schemas in ``schemas_dir``
    (the shipped ones by default); a request for a tenant outside ``tenants``
    fails the tenant-existence check. Yields the
    base URL. Callers that switch ``config_manager``'s system config between
    tests also clear ``BackendRegistry`` instances, since the shared search
    backend keeps the manager it was first built with.
    """
    from unittest.mock import patch

    import uvicorn
    from fastapi import FastAPI

    from cogniverse_runtime.routers import search

    known = set(tenants)

    async def _tenant_registered(tenant_id: str) -> None:
        if tenant_id not in known:
            raise AssertionError(f"search reached unregistered tenant {tenant_id!r}")

    app = FastAPI()
    app.include_router(search.router, prefix="/search")
    app.dependency_overrides[search.get_config_manager_dependency] = lambda: (
        config_manager
    )
    app.dependency_overrides[search.get_schema_loader_dependency] = lambda: (
        FilesystemSchemaLoader(schemas_dir)
    )

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    )
    with patch(
        "cogniverse_runtime.routers.search.assert_tenant_exists",
        new=_tenant_registered,
    ):
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.monotonic() + 20
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.02)
        if not server.started:
            raise RuntimeError("uvicorn did not start the search route")
        try:
            yield f"http://127.0.0.1:{port}"
        finally:
            server.should_exit = True
            thread.join(timeout=20)


# A query Vespa answers while its content node is outside its ideal state:
# HTTP 200, no errors, partial coverage, here with no hits. Keys are in the
# order pyvespa hands a decoded body back (sorted), so an error quoting the
# coverage it read prints the same as this dict.
NON_IDEAL_STATE_ANSWER = {
    "root": {
        "id": "toplevel",
        "relevance": 1.0,
        "fields": {"totalCount": 0},
        "coverage": {
            "coverage": 97,
            "degraded": {
                "adaptive-timeout": False,
                "match-phase": False,
                "non-ideal-state": True,
                "timeout": False,
            },
            "documents": 36,
            "full": False,
            "nodes": 1,
            "results": 1,
            "resultsFull": 0,
        },
    }
}


# A float_float query on 1,000 DOCCI images (tenant qp:docci) whose ranking
# outran its 2 s budget: HTTP 200, no errors, coverage degraded by timeout
# alone, the hits ranked before the soft timeout. Recorded from Vespa 8.668.5
# on 2026-11-24 with a 200-token query.
SOFT_TIMEOUT_ANSWER = {
    "root": {
        "id": "toplevel",
        "relevance": 1.0,
        "fields": {"totalCount": 319},
        "coverage": {
            "coverage": 32,
            "documents": 319,
            "degraded": {
                "match-phase": False,
                "timeout": True,
                "adaptive-timeout": False,
                "non-ideal-state": False,
            },
            "full": False,
            "nodes": 1,
            "results": 1,
            "resultsFull": 0,
        },
        "children": [
            {
                "id": "id:content:image_colpali_mv_qp_docci::0383dbec2cd4a863cf28691fc1ed0dbea5c37363d2bd3009ead5fdbe745a1882_seg_0",
                "relevance": 30.434998102486134,
                "source": "cogniverse_content",
                "fields": {
                    "sddocname": "image_colpali_mv_qp_docci",
                    "documentid": "id:content:image_colpali_mv_qp_docci::0383dbec2cd4a863cf28691fc1ed0dbea5c37363d2bd3009ead5fdbe745a1882_seg_0",
                    "image_id": "0383dbec2cd4a863cf28691fc1ed0dbea5c37363d2bd3009ead5fdbe745a1882",
                    "image_title": "test_03969.jpg",
                    "source_url": "s3://cogniverse-ingest/qp:docci/0383dbec2cd4a863cf28691fc1ed0dbea5c37363d2bd3009ead5fdbe745a1882.jpg",
                    "creation_timestamp": 1795507080927,
                },
            },
            {
                "id": "id:content:image_colpali_mv_qp_docci::d7012e4229708d02f71986066ef694abcb265e76f6882679f612c24448b6f3a6_seg_0",
                "relevance": 30.31982032954693,
                "source": "cogniverse_content",
                "fields": {
                    "sddocname": "image_colpali_mv_qp_docci",
                    "documentid": "id:content:image_colpali_mv_qp_docci::d7012e4229708d02f71986066ef694abcb265e76f6882679f612c24448b6f3a6_seg_0",
                    "image_id": "d7012e4229708d02f71986066ef694abcb265e76f6882679f612c24448b6f3a6",
                    "image_title": "test_00432.jpg",
                    "source_url": "s3://cogniverse-ingest/qp:docci/d7012e4229708d02f71986066ef694abcb265e76f6882679f612c24448b6f3a6.jpg",
                    "creation_timestamp": 1795507080269,
                },
            },
            {
                "id": "id:content:image_colpali_mv_qp_docci::19d6723a2b1d71781cbe8dc31ff50d3561bf5fd42533e24aa8073792e5edf093_seg_0",
                "relevance": 29.60606314241886,
                "source": "cogniverse_content",
                "fields": {
                    "sddocname": "image_colpali_mv_qp_docci",
                    "documentid": "id:content:image_colpali_mv_qp_docci::19d6723a2b1d71781cbe8dc31ff50d3561bf5fd42533e24aa8073792e5edf093_seg_0",
                    "image_id": "19d6723a2b1d71781cbe8dc31ff50d3561bf5fd42533e24aa8073792e5edf093",
                    "image_title": "test_03118.jpg",
                    "source_url": "s3://cogniverse-ingest/qp:docci/19d6723a2b1d71781cbe8dc31ff50d3561bf5fd42533e24aa8073792e5edf093.jpg",
                    "creation_timestamp": 1795507018143,
                },
            },
        ],
    }
}


class DegradeConfigQueries:
    """An ``InterceptFaultProxy`` intercept answering every search query on
    ``config_metadata`` with ``NON_IDEAL_STATE_ANSWER``, as Vespa answers
    while its content node is outside its ideal state.

    ``queries`` lists the YQL of each degraded answer, in order. Every other
    request, document API reads and writes included, is forwarded to Vespa.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.queries: list[str] = []

    def __call__(self, method: str, path: str, body: bytes):
        if method != "POST" or not path.startswith("/search/"):
            return None
        [yql] = parse_qs(urlsplit(path).query).get("yql") or [
            json.loads(body or b"{}").get("yql", "")
        ]
        if " from config_metadata " not in yql:
            return None
        with self._lock:
            self.queries.append(yql)
        return 200, NON_IDEAL_STATE_ANSWER
