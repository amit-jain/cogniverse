"""The Embedding Atlas over multi-vector frame embeddings in real Vespa.

Frames of the shipped ``video_colpali_smol500_mv_frame`` schema are fed with
full-size per-patch embeddings (1024 patches of 320 bfloat16 values each), so
reading them is as heavy as reading real ColQwen frames. Every embedding cell
is a bfloat16 value, so each frame's mean over its patches is exact in float64
whatever order the patches are summed in, and the atlas must reproduce it bit
for bit.
"""

from __future__ import annotations

import importlib.util
import threading
import tracemalloc
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd
import pytest
import requests
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sklearn.decomposition import PCA

from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_foundation.config.unified_config import BackendProfileConfig
from cogniverse_runtime.routers import admin, embedding_atlas
from cogniverse_vespa._vespa_factory import make_vespa_app
from cogniverse_vespa.search_backend import VISIT_PAGE_DOCUMENTS
from tests.utils.http_fault_proxy import InterceptFaultProxy
from tests.utils.vespa_test_helpers import deploy_tenant_schema

pytestmark = [pytest.mark.integration]

BASE_SCHEMA = "video_colpali_smol500_mv_frame"
PATCHES = 1024
DIMENSIONS = 320
FRAMES = 40
WITHOUT_EMBEDDING = 2
# The fields an atlas of this schema reads: its embedding, then the title and
# text fields it declares, in the atlas's order of preference.
ATLAS_FIELDS = "embedding,video_title,video_id"
# One frame's patch embedding as parsed JSON: a Python float (24 bytes) and
# its list slot (8 bytes) per cell, 10,485,760 bytes.
FRAME_TENSOR_BYTES = PATCHES * DIMENSIONS * 32
# Peak traced allocation of one atlas read: the frame being pooled and the
# one being parsed, 20,971,520 bytes. Reading the whole visit before pooling
# holds all 40 frames.
READ_PEAK_BOUND = 2 * FRAME_TENSOR_BYTES
# The projection's SVD runs on a multithreaded BLAS whose summation order
# varies run to run; two projections of the same vectors differ by ~1e-16.
COORD_ATOL = 1e-12

_SCRIPT = Path(__file__).parents[3] / "scripts" / "export_backend_embeddings.py"


def _bfloat16(values: np.ndarray) -> np.ndarray:
    """``values`` truncated to what a bfloat16 tensor cell stores."""
    bits = values.astype(np.float32).view(np.uint32) & np.uint32(0xFFFF0000)
    return bits.view(np.float32)


@pytest.fixture(scope="module")
def client(config_manager, schema_loader):
    app = FastAPI()
    app.include_router(admin.router, prefix="/admin")
    app.include_router(embedding_atlas.router, prefix="/admin/tenant")
    admin.set_config_manager(config_manager)
    admin.set_schema_loader(schema_loader)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def frames(vespa_instance, config_manager):
    """A tenant with the ``frames`` profile on the shipped frame schema, fed
    ``FRAMES`` frames with patch embeddings and ``WITHOUT_EMBEDDING`` frames
    not yet embedded."""
    tenant = f"atlasmv{uuid.uuid4().hex[:6]}:main"
    config_manager.add_backend_profile(
        BackendProfileConfig(
            profile_name="frames",
            type="video",
            schema_name=BASE_SCHEMA,
            embedding_model="TomoroAI/tomoro-colqwen3-embed-4b",
        ),
        tenant_id=tenant,
    )
    schema = deploy_tenant_schema(
        vespa_instance,
        tenant_id=tenant,
        base_schema_name=BASE_SCHEMA,
        config_manager=config_manager,
    )
    rng = np.random.default_rng(7)
    patches, fields, feed = {}, {}, []
    for index in range(FRAMES):
        frame_id = f"frame_{index:03d}"
        patches[frame_id] = _bfloat16(rng.normal(0.0, 0.1, (PATCHES, DIMENSIONS)))
        fields[frame_id] = {
            "video_id": "clip",
            "video_title": f"Frame {index}",
            "segment_id": index,
        }
        feed.append(
            {
                "id": frame_id,
                "fields": {
                    **fields[frame_id],
                    "embedding": {
                        "blocks": {
                            str(patch): row.tolist()
                            for patch, row in enumerate(patches[frame_id])
                        }
                    },
                },
            }
        )
    for index in range(WITHOUT_EMBEDDING):
        frame_id = f"pending_{index}"
        fields[frame_id] = {
            "video_id": "clip",
            "video_title": f"Pending {index}",
            "segment_id": FRAMES + index,
        }
        feed.append({"id": frame_id, "fields": fields[frame_id]})
    failures = []

    def record(response, data_id):
        if not response.is_successful():
            failures.append((data_id, response.status_code, response.json))

    app = make_vespa_app(url="http://localhost", port=vespa_instance["http_port"])
    app.feed_iterable(
        feed, schema=schema, namespace="content", callback=record, max_workers=4
    )
    assert failures == []
    return {
        "tenant": tenant,
        "schema": schema,
        "patches": patches,
        "pooled": {
            frame_id: rows.astype(np.float64).mean(axis=0)
            for frame_id, rows in patches.items()
        },
        "fields": fields,
    }


@pytest.fixture(scope="module")
def backend(frames, config_manager, schema_loader):
    """The tenant's Vespa backend as the atlas resolves it."""
    return BackendRegistry.get_instance().get_ingestion_backend(
        "vespa",
        tenant_id=frames["tenant"],
        config_manager=config_manager,
        schema_loader=schema_loader,
    )


def _atlas(client, tenant: str, **params):
    return client.get(
        f"/admin/tenant/{tenant}/embeddings/atlas",
        params={"profile": "frames", **params},
    )


def _assert_same_map(body: dict, expected: dict) -> None:
    """``body`` is ``expected``: the same facts and the same points, each
    placed within ``COORD_ATOL``. Vespa's visit order varies between reads,
    so points are matched by id."""
    facts = ("tenant_id", "profile", "schema_name", "embedding_field")
    facts += ("dimensions", "without_embedding")
    assert [body[name] for name in facts] == [expected[name] for name in facts]
    points = {p["id"]: p for p in body["points"]}
    wanted = {p["id"]: p for p in expected["points"]}
    assert len(points) == len(body["points"])
    assert {i: (p["title"], p["text"]) for i, p in points.items()} == {
        i: (p["title"], p["text"]) for i, p in wanted.items()
    }
    order = sorted(wanted)
    assert np.allclose(
        [[points[i]["x"], points[i]["y"]] for i in order],
        [[wanted[i]["x"], wanted[i]["y"]] for i in order],
        rtol=0,
        atol=COORD_ATOL,
    )
    assert body["explained_variance"] == pytest.approx(
        expected["explained_variance"], rel=0, abs=COORD_ATOL
    )


def _visit_path(schema: str) -> str:
    return f"/document/v1/content/{schema}/docid"


def _visit_params(path: str) -> dict:
    return {name: values[0] for name, values in parse_qs(urlsplit(path).query).items()}


def _recording_visits(upstream: str, frames: dict, pages: list):
    """An intercept forwarding every visit of the tenant's schema itself and
    appending (request params, document ids answered, continuation answered)
    to ``pages``."""

    def intercept(method, path, _body):
        if method != "GET" or urlsplit(path).path != _visit_path(frames["schema"]):
            return None
        page = requests.get(upstream + path, timeout=60)
        answered = page.json()
        pages.append(
            (
                _visit_params(path),
                [d["id"].split("::", 1)[1] for d in answered.get("documents", [])],
                answered.get("continuation"),
            )
        )
        return page.status_code, page.content

    return intercept


@contextmanager
def _vespa_through(proxy, config_manager, http_port):
    """Every backend the registry builds reaches Vespa through ``proxy``."""
    registry = BackendRegistry.get_instance()
    system = config_manager.get_system_config()
    system.backend_port = proxy.port
    config_manager.set_system_config(system)
    registry.clear_instances()
    try:
        yield proxy
    finally:
        system = config_manager.get_system_config()
        system.backend_port = http_port
        config_manager.set_system_config(system)
        registry.clear_instances()


class TestAtlasOfMultiVectorFrames:
    def test_each_frame_is_placed_by_the_mean_of_its_patches(self, client, frames):
        response = _atlas(client, frames["tenant"])
        assert response.status_code == 200, response.text
        body = response.json()
        assert (
            body["tenant_id"],
            body["profile"],
            body["schema_name"],
            body["embedding_field"],
            body["dimensions"],
            body["without_embedding"],
        ) == (
            frames["tenant"],
            "frames",
            frames["schema"],
            "embedding",
            DIMENSIONS,
            WITHOUT_EMBEDDING,
        )
        ids = [point["id"] for point in body["points"]]
        assert sorted(ids) == sorted(frames["pooled"])
        assert {p["id"]: (p["title"], p["text"]) for p in body["points"]} == {
            frame_id: (frames["fields"][frame_id]["video_title"], None)
            for frame_id in frames["pooled"]
        }

        pooled = np.vstack([frames["pooled"][frame_id] for frame_id in ids])
        coords, shares = embedding_atlas.project(pooled)
        assert np.allclose(
            [[p["x"], p["y"]] for p in body["points"]], coords, rtol=0, atol=COORD_ATOL
        )
        assert body["explained_variance"] == pytest.approx(
            shares, rel=0, abs=COORD_ATOL
        )
        independent = PCA(n_components=2).fit(pooled)
        assert np.allclose(
            np.abs(coords), np.abs(independent.transform(pooled)), rtol=0, atol=1e-9
        )
        assert shares == pytest.approx(
            independent.explained_variance_ratio_.tolist(), rel=1e-9
        )

    def test_the_reader_keeps_one_pooled_vector_per_frame(
        self, frames, config_manager, schema_loader
    ):
        read = embedding_atlas._read_documents(
            frames["tenant"], "frames", 500, config_manager, schema_loader
        )
        ids = [document["id"] for document in read.documents]
        assert sorted(read.documents, key=lambda d: d["id"]) == [
            {
                "id": frame_id,
                "title": frames["fields"][frame_id]["video_title"],
                "text": None,
            }
            for frame_id in sorted(frames["pooled"])
        ]
        assert read.vectors.shape == (FRAMES, DIMENSIONS)
        assert read.vectors.tolist() == [
            frames["pooled"][frame_id].tolist() for frame_id in ids
        ]
        assert read.without_embedding == WITHOUT_EMBEDDING

    def test_the_limit_reads_one_page_of_that_many_documents(
        self, client, frames, config_manager, vespa_instance
    ):
        http_port = vespa_instance["http_port"]
        pages = []
        intercept = _recording_visits(f"http://localhost:{http_port}", frames, pages)
        with InterceptFaultProxy(f"http://localhost:{http_port}", intercept) as proxy:
            with _vespa_through(proxy, config_manager, http_port):
                response = _atlas(client, frames["tenant"], limit=5)
        assert response.status_code == 200, response.text
        body = response.json()
        assert [
            (params.get("continuation"), params["wantedDocumentCount"])
            for params, _, _ in pages
        ] == [(None, "5")]
        read = pages[0][1][:5]
        assert [p["id"] for p in body["points"]] == [
            frame_id for frame_id in read if frame_id in frames["pooled"]
        ]
        assert body["without_embedding"] == len(
            [frame_id for frame_id in read if frame_id not in frames["pooled"]]
        )

    def test_the_read_holds_at_most_two_frames_of_tensor_data(self, client, frames):
        warm = _atlas(client, frames["tenant"])
        assert warm.status_code == 200, warm.text
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            response = _atlas(client, frames["tenant"])
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        _assert_same_map(response.json(), warm.json())
        print(f"atlas read peak traced allocation: {peak} bytes")
        assert peak < READ_PEAK_BOUND, (
            f"an atlas read of {FRAMES} frames peaked at {peak} bytes, over the "
            f"{READ_PEAK_BOUND} bytes two frames' tensors take"
        )

    def test_the_visit_asks_for_the_atlas_fields_page_by_page(
        self, client, frames, config_manager, vespa_instance
    ):
        http_port = vespa_instance["http_port"]
        field_set = f"{frames['schema']}:{ATLAS_FIELDS}"
        pages = []
        intercept = _recording_visits(f"http://localhost:{http_port}", frames, pages)
        with InterceptFaultProxy(f"http://localhost:{http_port}", intercept) as proxy:
            with _vespa_through(proxy, config_manager, http_port):
                response = _atlas(client, frames["tenant"])
        assert response.status_code == 200, response.text
        assert [
            (params["selection"], params["fieldSet"], params["wantedDocumentCount"])
            for params, _, _ in pages
        ] == [("true", field_set, str(VISIT_PAGE_DOCUMENTS))] * len(pages)
        # Each page asks for the continuation the page before it answered,
        # and the visit ends at the page that answers none.
        assert [params.get("continuation") for params, _, _ in pages] == [
            None,
            *[continuation for _, _, continuation in pages[:-1]],
        ]
        assert pages[-1][2] is None
        assert sorted(i for _, ids, _ in pages for i in ids) == sorted(frames["fields"])
        assert sorted(p["id"] for p in response.json()["points"]) == sorted(
            frames["pooled"]
        )


class TestAtlasReadFaults:
    def _fail_second_page(self, frames, fault):
        seen = []

        def intercept(method, path, body):
            if method != "GET" or urlsplit(path).path != _visit_path(frames["schema"]):
                return None
            seen.append(_visit_params(path))
            return fault(path) if len(seen) == 2 else None

        return seen, intercept

    def _expected_failure(self, frames, failure):
        return {
            "error": "embedding_export_failed",
            "message": "Reading the documents of profile 'frames' failed; the "
            "runtime log names the cause.",
            "failure": failure,
            "tenant_id": frames["tenant"],
            "profile": "frames",
        }

    def test_a_page_failing_mid_visit_is_an_error_not_a_partial_map(
        self, client, frames, config_manager, vespa_instance
    ):
        http_port = vespa_instance["http_port"]
        seen, intercept = self._fail_second_page(
            frames, lambda _path: (503, {"message": "visitor session lost"})
        )
        with InterceptFaultProxy(f"http://localhost:{http_port}", intercept) as proxy:
            with _vespa_through(proxy, config_manager, http_port):
                response = _atlas(client, frames["tenant"])
        assert response.status_code == 502, response.text
        assert response.json()["detail"] == self._expected_failure(
            frames, "RuntimeError"
        )
        assert ["continuation" in params for params in seen] == [False, True]

    def test_a_page_cut_short_is_an_error_not_a_partial_map(
        self, client, frames, config_manager, vespa_instance
    ):
        http_port = vespa_instance["http_port"]
        upstream = f"http://localhost:{http_port}"

        def cut_short(path):
            page = requests.get(upstream + path, timeout=60)
            return 200, page.content[: len(page.content) // 2]

        seen, intercept = self._fail_second_page(frames, cut_short)
        with InterceptFaultProxy(upstream, intercept) as proxy:
            with _vespa_through(proxy, config_manager, http_port):
                response = _atlas(client, frames["tenant"])
        assert response.status_code == 502, response.text
        assert response.json()["detail"] == self._expected_failure(
            frames, "RuntimeError"
        )
        assert ["continuation" in params for params in seen] == [False, True]


class TestConcurrentAtlasReads:
    def test_concurrent_reads_each_get_the_whole_map(self, client, frames):
        expected = _atlas(client, frames["tenant"])
        assert expected.status_code == 200, expected.text
        readers = 4
        barrier = threading.Barrier(readers)

        def read(_):
            barrier.wait(timeout=60)
            response = _atlas(client, frames["tenant"])
            return response.status_code, response.json()

        with ThreadPoolExecutor(max_workers=readers) as pool:
            results = list(pool.map(read, range(readers)))
        assert [status for status, _ in results] == [200] * readers
        for _, body in results:
            _assert_same_map(body, expected.json())


class TestBackendDocumentReads:
    def _full_id(self, frames, frame_id):
        return f"id:content:{frames['schema']}::{frame_id}"

    def test_iter_documents_reads_only_the_named_fields(self, backend, frames):
        documents = list(
            backend.iter_documents(schema=frames["schema"], fields=["video_title"])
        )
        assert sorted(documents, key=lambda d: d["id"]) == [
            {
                "id": self._full_id(frames, frame_id),
                "video_title": values["video_title"],
            }
            for frame_id, values in sorted(frames["fields"].items())
        ]

    def test_iter_documents_stops_at_max_documents(self, backend, frames):
        whole = list(
            backend.iter_documents(schema=frames["schema"], fields=["video_title"])
        )
        first = list(
            backend.iter_documents(
                schema=frames["schema"], fields=["video_title"], max_documents=5
            )
        )
        by_id = {document["id"]: document for document in whole}
        assert len({document["id"] for document in first}) == 5
        assert first == [by_id[document["id"]] for document in first]

    def test_export_without_embeddings_drops_every_tensor_field(self, backend, frames):
        documents = backend.export_embeddings(
            schema=frames["schema"], include_embeddings=False
        )
        assert {d["id"]: sorted(d) for d in documents} == {
            self._full_id(frames, frame_id): [
                "id",
                "segment_id",
                "video_id",
                "video_title",
            ]
            for frame_id in frames["fields"]
        }
        assert sorted(documents, key=lambda d: d["id"]) == [
            {"id": self._full_id(frames, frame_id), **values}
            for frame_id, values in sorted(frames["fields"].items())
        ]

    def test_export_with_embeddings_returns_the_stored_patches(self, backend, frames):
        documents = backend.export_embeddings(schema=frames["schema"], max_documents=2)
        assert len(documents) == 2
        for document in documents:
            frame_id = document["id"].split("::", 1)[1]
            embedding = document.pop("embedding")
            assert document == {
                "id": self._full_id(frames, frame_id),
                **frames["fields"][frame_id],
            }
            assert sorted(embedding["blocks"], key=int) == [
                str(patch) for patch in range(PATCHES)
            ]
            assert np.array_equal(
                np.array(
                    [embedding["blocks"][str(patch)] for patch in range(PATCHES)],
                    dtype=np.float32,
                ),
                frames["patches"][frame_id],
            )


class TestExportScript:
    def test_the_script_writes_each_frames_pooled_embedding(
        self, frames, vespa_instance, tmp_path
    ):
        spec = importlib.util.spec_from_file_location(
            "export_backend_embeddings", _SCRIPT
        )
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        exporter = script.BackendEmbeddingExporter(
            script.get_backend(
                "vespa",
                url=f"http://localhost:{vespa_instance['http_port']}",
                schema=frames["schema"],
            )
        )
        written = exporter.export_embeddings(
            output_path=str(tmp_path / "frames.parquet"),
            schema=frames["schema"],
            profile="frames",
            reduce_dims=False,
        )
        frame = pd.read_parquet(written)
        assert sorted(frame.columns) == sorted(
            [
                "id",
                "source_type",
                "relevance_score",
                "video_id",
                "video_title",
                "segment_id",
                "text",
                "embedding_dim",
                "export_schema",
                "encoder_profile",
                "embedding",
                "cluster",
            ]
        )
        rows = {row["id"].split("::", 1)[1]: row for row in frame.to_dict("records")}
        assert sorted(rows) == sorted(frames["pooled"])
        assert {
            frame_id: (row["video_title"], row["segment_id"], row["embedding_dim"])
            for frame_id, row in rows.items()
        } == {
            frame_id: (
                frames["fields"][frame_id]["video_title"],
                frames["fields"][frame_id]["segment_id"],
                DIMENSIONS,
            )
            for frame_id in frames["pooled"]
        }
        assert {
            frame_id: np.asarray(row["embedding"], dtype=np.float32).tolist()
            for frame_id, row in rows.items()
        } == {
            frame_id: patches.mean(axis=0, dtype=np.float32).tolist()
            for frame_id, patches in frames["patches"].items()
        }
