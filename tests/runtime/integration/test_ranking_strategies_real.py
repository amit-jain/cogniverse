"""Real-Vespa integration coverage for every ranking strategy of the default
video profile, embedded by the served model.

- Deploys the video schema for tenant ``test:unit`` via ``vespa_instance``.
- Seeds three documents embedded by the cluster's EmbeddingGemma 2 service.
- Drives every rank profile in the schema through the production
  ``VespaSearchBackend.search`` against the real backend and asserts the
  returned results are non-empty, descending-ranked, and shape-correct.

The strategy names below are the schema's rank-profile names — the same
values the backend validates each query's ``strategy`` against.
"""

from __future__ import annotations

import json
import logging
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import requests
from PIL import Image

from cogniverse_core.query.encoders import EmbeddingGemma2QueryEncoder
from cogniverse_core.registries.schema_registry import DeployedSchemaNames
from cogniverse_foundation.config.unified_config import BackendProfileConfig
from cogniverse_foundation.config.utils import RankingUnavailableError, get_config
from cogniverse_vespa.search_backend import VespaSearchBackend
from tests.fixtures.colpali_opt_in import COLPALI_SCHEMAS
from tests.runtime.integration.conftest import VIDEO_SCHEMA
from tests.utils.omni_stand_in import DIMENSIONS, sign_bits
from tests.utils.vespa_test_helpers import deploy_tenant_schema, schema_tensor_dim

logger = logging.getLogger(__name__)

TENANT_ID = "test:unit"
TENANT_SCHEMA_NAME = f"{VIDEO_SCHEMA}_test_unit"
PROFILE_NAME = "test_chunks"
SOURCE_COLLAPSE_TENANT_ID = "source_collapse:unit"
SOURCE_COLLAPSE_PROFILE_NAME = "test_source_collapse"
(SOURCE_COLLAPSE_SCHEMA_NAME,) = {s for s in COLPALI_SCHEMAS if s.endswith("_mv_frame")}

TEXT_ONLY_STRATEGIES = ["bm25_only"]
VISUAL_STRATEGIES = ["default", "binary_binary", "float_binary", "phased"]
HYBRID_STRATEGIES = ["hybrid_binary_bm25", "hybrid_bm25_binary"]


def test_every_ranking_of_the_schema_is_exercised():
    assert sorted(
        TEXT_ONLY_STRATEGIES + VISUAL_STRATEGIES + HYBRID_STRATEGIES
    ) == sorted(_shipped_rank_profiles())


def _embeddings_to_vespa_tensors(embeddings: np.ndarray):
    """Convert (num_patches, 320) float32 embeddings to Vespa tensor format."""
    float_dict = {str(idx): vector.tolist() for idx, vector in enumerate(embeddings)}
    binarized = np.packbits(
        np.where(embeddings > 0, 1, 0).astype(np.uint8), axis=1
    ).astype(np.int8)
    binary_dict = {str(idx): vector.tolist() for idx, vector in enumerate(binarized)}
    return float_dict, binary_dict


FLOAT_ORDER = ["default_rank_high", "default_rank_mid", "default_rank_low"]
BINARY_ORDER = ["default_rank_low", "default_rank_mid", "default_rank_high"]

# The query of the default-ranking corpus: its first 8 values weigh most, the
# 24 from 24 on almost nothing, every other one 1.
RANKING_QUERY = np.ones(DIMENSIONS, dtype=np.float32)
RANKING_QUERY[0:8] = 10.0
RANKING_QUERY[24:48] = 0.01


def _bits_against_the_query_on(negated: slice) -> dict:
    """The sign bits of a document that opposes ``RANKING_QUERY`` on
    ``negated``: as many bits apart as it spans, and the lower scored by the
    float ranking the more the query weighs those values."""
    vector = np.ones(DIMENSIONS, dtype=np.float32)
    vector[negated] = -1.0
    return {"values": sign_bits(vector)}


def _manual_embedding(scale_x: float, scale_y: float, dim: int) -> np.ndarray:
    """Build a one-patch embedding with a deterministic 2D signal."""
    embedding = np.zeros((1, dim), dtype=np.float32)
    embedding[0, 0] = scale_x
    embedding[0, 1] = scale_y
    return embedding


@pytest.fixture(scope="module")
def encoder(remote_inference):
    return EmbeddingGemma2QueryEncoder(
        remote_inference.resolve("vllm_omni_embed").base_url
    )


@pytest.fixture(scope="module")
def seeded_ranking_corpus(vespa_instance, encoder):
    """Feed three docs embedded by the served model into Vespa."""
    test_docs = [
        {
            "color": (255, 0, 0),
            "title": "Sunset landscape ocean horizon",
            "video_id": "ranking_sunset_vid",
            "transcript": "the sun sets over the ocean horizon at golden hour",
        },
        {
            "color": (0, 0, 255),
            "title": "Ocean waves coastal scene",
            "video_id": "ranking_ocean_vid",
            "transcript": "ocean waves crash against the rocky coast under cloudy sky",
        },
        {
            "color": (0, 128, 0),
            "title": "Forest trail nature walk",
            "video_id": "ranking_forest_vid",
            "transcript": "person walking through dense green forest along trail",
        },
    ]

    http_port = vespa_instance["http_port"]

    for i, doc_info in enumerate(test_docs):
        img = Image.new("RGB", (224, 224), color=doc_info["color"])
        doc_id = f"ranking_strat_doc_{i}"
        vespa_doc = {
            "fields": {
                "video_id": doc_info["video_id"],
                "video_title": doc_info["title"],
                "segment_id": 0,
                "start_time": 0.0,
                "end_time": 5.0,
                "segment_description": doc_info["title"],
                "audio_transcript": doc_info["transcript"],
                "embedding_binary": {"values": sign_bits(encoder.encode_image(img))},
            }
        }
        resp = requests.post(
            f"http://localhost:{http_port}/document/v1/video/{TENANT_SCHEMA_NAME}/docid/{doc_id}",
            json=vespa_doc,
            timeout=10,
        )
        assert resp.status_code in (200, 201), (
            f"Failed to feed doc {doc_id}: {resp.status_code}: {resp.text[:200]}"
        )

    time.sleep(5)
    yield test_docs

    for i in range(len(test_docs)):
        doc_id = f"ranking_strat_doc_{i}"
        try:
            requests.delete(
                f"http://localhost:{http_port}/document/v1/video/{TENANT_SCHEMA_NAME}/docid/{doc_id}",
                timeout=5,
            )
        except Exception:
            pass


@pytest.fixture(scope="module")
def phased_default_ranking_corpus(vespa_instance):
    """Three docs whose binary order differs from their float rerank order."""
    docs = [
        {
            "doc_id": "phased_default_doc_0",
            "source_id": "default_rank_low",
            "negated": slice(0, 8),
        },
        {
            "doc_id": "phased_default_doc_1",
            "source_id": "default_rank_mid",
            "negated": slice(8, 24),
        },
        {
            "doc_id": "phased_default_doc_2",
            "source_id": "default_rank_high",
            "negated": slice(24, 48),
        },
    ]

    http_port = vespa_instance["http_port"]

    for doc_info in docs:
        vespa_doc = {
            "fields": {
                "video_id": doc_info["source_id"],
                "video_title": doc_info["source_id"],
                "segment_id": 0,
                "start_time": 0.0,
                "end_time": 5.0,
                "segment_description": doc_info["source_id"],
                "audio_transcript": "",
                "embedding_binary": _bits_against_the_query_on(doc_info["negated"]),
            }
        }
        resp = requests.post(
            f"http://localhost:{http_port}/document/v1/video/{TENANT_SCHEMA_NAME}/docid/{doc_info['doc_id']}",
            json=vespa_doc,
            timeout=10,
        )
        assert resp.status_code in (200, 201), (
            f"Failed to feed doc {doc_info['doc_id']}: {resp.status_code}: {resp.text[:200]}"
        )

    time.sleep(5)
    yield FLOAT_ORDER

    for doc_info in docs:
        try:
            requests.delete(
                f"http://localhost:{http_port}/document/v1/video/{TENANT_SCHEMA_NAME}/docid/{doc_info['doc_id']}",
                timeout=5,
            )
        except Exception:
            pass


@pytest.fixture(scope="module")
def source_collapse_schema(vespa_instance, config_manager):
    """Deploy a dedicated video schema for the collapse-by-source corpus."""
    config_manager.add_backend_profile(
        BackendProfileConfig(
            profile_name=SOURCE_COLLAPSE_PROFILE_NAME,
            type="video",
            schema_name=SOURCE_COLLAPSE_SCHEMA_NAME,
            embedding_model="TomoroAI/tomoro-colqwen3-embed-4b",
            model_loader="colpali",
        ),
        tenant_id=SOURCE_COLLAPSE_TENANT_ID,
    )
    return deploy_tenant_schema(
        vespa_instance,
        tenant_id=SOURCE_COLLAPSE_TENANT_ID,
        base_schema_name=SOURCE_COLLAPSE_SCHEMA_NAME,
        config_manager=config_manager,
    )


@pytest.fixture(scope="module")
def seeded_source_collapse_corpus(vespa_instance, source_collapse_schema):
    """Feed a source-skewed corpus for collapse-by-source integration tests."""
    http_port = vespa_instance["http_port"]
    embedding_dim = schema_tensor_dim(SOURCE_COLLAPSE_SCHEMA_NAME, "embedding")
    schema_name = source_collapse_schema

    source_a_vectors = [(1.0, 1.0 - i * 0.01) for i in range(50)]
    source_b_vectors = [
        (0.90, 0.00),
        (0.80, 0.10),
        (0.70, 0.20),
        (0.60, 0.30),
        (0.50, 0.40),
        (0.40, 0.50),
        (0.30, 0.60),
        (0.20, 0.70),
        (0.10, 0.80),
    ]

    fed_docs = []

    for i, (x, y) in enumerate(source_a_vectors):
        doc_id = f"collapse_big_source_doc_{i:02d}"
        image = _manual_embedding(x, y, embedding_dim)
        float_dict, binary_dict = _embeddings_to_vespa_tensors(image)
        fed_docs.append(
            (
                doc_id,
                "collapse_big_source",
                f"big source frame {i}",
                float_dict,
                binary_dict,
            )
        )

    for i, (x, y) in enumerate(source_b_vectors):
        doc_id = f"collapse_other_source_doc_{i:02d}"
        source_id = f"collapse_other_source_{i:02d}"
        image = _manual_embedding(x, y, embedding_dim)
        float_dict, binary_dict = _embeddings_to_vespa_tensors(image)
        fed_docs.append(
            (doc_id, source_id, f"other source frame {i}", float_dict, binary_dict)
        )

    for doc_id, video_id, title, float_dict, binary_dict in fed_docs:
        vespa_doc = {
            "fields": {
                "video_id": video_id,
                "video_title": title,
                "segment_id": 0,
                "start_time": 0.0,
                "end_time": 5.0,
                "segment_description": title,
                "audio_transcript": title,
                "embedding": float_dict,
                "embedding_binary": binary_dict,
            }
        }
        resp = requests.post(
            f"http://localhost:{http_port}/document/v1/video/{schema_name}/docid/{doc_id}",
            json=vespa_doc,
            timeout=10,
        )
        assert resp.status_code in (200, 201), (
            f"Failed to feed doc {doc_id}: {resp.status_code}: {resp.text[:200]}"
        )

    time.sleep(5)
    yield {
        "source_a_doc_ids": [f"collapse_big_source_doc_{i:02d}" for i in range(50)],
        "source_b_doc_ids": [f"collapse_other_source_doc_{i:02d}" for i in range(9)],
        "source_a_id": "collapse_big_source",
    }

    for doc_id, *_ in fed_docs:
        try:
            requests.delete(
                f"http://localhost:{http_port}/document/v1/video/{schema_name}/docid/{doc_id}",
                timeout=5,
            )
        except Exception:
            pass


@pytest.fixture(scope="module")
def search_backend(vespa_instance, config_manager, schema_loader):
    """Production VespaSearchBackend wired to the real test Vespa + config.

    Profiles come from the same ConfigManager the search router uses, so
    ``profile=test_chunks`` resolves to the seeded
    ``{VIDEO_SCHEMA}_test_unit`` schema and each query's
    ``strategy`` is validated against that schema's rank profiles.
    """
    cfg = get_config(tenant_id=TENANT_ID, config_manager=config_manager)
    backend_section = cfg.get("backend", {})
    config = {
        "url": "http://localhost",
        "port": vespa_instance["http_port"],
        "profiles": backend_section.get("profiles", {}),
        "default_profiles": backend_section.get("default_profiles", {}),
    }
    return VespaSearchBackend(
        config=config,
        config_manager=config_manager,
        schema_loader=schema_loader,
        is_schema_deployed=DeployedSchemaNames(config_manager),
    )


@pytest.fixture(scope="module")
def source_collapse_search_backend(
    vespa_instance, config_manager, schema_loader, source_collapse_schema
):
    """Backend wired to the isolated collapse-by-source tenant/profile."""
    cfg = get_config(tenant_id=SOURCE_COLLAPSE_TENANT_ID, config_manager=config_manager)
    backend_section = cfg.get("backend", {})
    config = {
        "url": "http://localhost",
        "port": vespa_instance["http_port"],
        "profiles": backend_section.get("profiles", {}),
        "default_profiles": backend_section.get("default_profiles", {}),
    }
    return VespaSearchBackend(
        config=config,
        config_manager=config_manager,
        schema_loader=schema_loader,
        is_schema_deployed=DeployedSchemaNames(config_manager),
    )


def _assert_results_well_formed(results, strategy):
    """Common shape/order assertions on a strategy's search results."""
    assert isinstance(results, list), (
        f"{strategy} must return list, got {type(results)}"
    )
    assert len(results) > 0, f"{strategy} returned 0 results from seeded ranking corpus"
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True), (
        f"{strategy} results not in descending relevance order: {scores}"
    )
    for r in results:
        video_id = r.document.metadata.get("source_id", "")
        assert video_id.startswith("ranking_"), (
            f"{strategy} returned doc outside seeded corpus: {video_id}"
        )


@pytest.mark.integration
@pytest.mark.requires_vespa
@pytest.mark.requires_inference("vllm_omni_embed")
class TestRankingStrategiesReal:
    """Every rank profile in the schema exercised against real Vespa and the served model."""

    @pytest.mark.parametrize("strategy", TEXT_ONLY_STRATEGIES)
    def test_text_only_strategy(self, strategy, search_backend, seeded_ranking_corpus):
        """Text-only strategies don't need query embeddings."""
        results = search_backend.search(
            {
                "query": "ocean waves",
                "type": "video",
                "profile": PROFILE_NAME,
                "strategy": strategy,
                "top_k": 10,
                "tenant_id": TENANT_ID,
            }
        )
        _assert_results_well_formed(results, strategy)

    @pytest.mark.parametrize("strategy", VISUAL_STRATEGIES)
    def test_visual_strategy(
        self,
        strategy,
        search_backend,
        encoder,
        seeded_ranking_corpus,
    ):
        """Visual strategies require pre-computed query embeddings."""
        embeddings = encoder.encode("ocean waves coastal")

        results = search_backend.search(
            {
                "query": "",
                "type": "video",
                "profile": PROFILE_NAME,
                "strategy": strategy,
                "top_k": 10,
                "tenant_id": TENANT_ID,
                "query_embeddings": embeddings,
            }
        )
        _assert_results_well_formed(results, strategy)

    @pytest.mark.parametrize("strategy", HYBRID_STRATEGIES)
    def test_hybrid_strategy(
        self,
        strategy,
        search_backend,
        encoder,
        seeded_ranking_corpus,
    ):
        """Hybrid strategies use both text query and visual embeddings."""
        embeddings = encoder.encode("ocean waves coastal")

        results = search_backend.search(
            {
                "query": "ocean coastal",
                "type": "video",
                "profile": PROFILE_NAME,
                "strategy": strategy,
                "top_k": 10,
                "tenant_id": TENANT_ID,
                "query_embeddings": embeddings,
            }
        )
        _assert_results_well_formed(results, strategy)


RANKED_FLOAT = "ranked_float"
RANKED_BINARY = "ranked_binary"
UNRANKED = "ranked_by_nothing"
MISRANKED = "ranked_by_a_missing_profile"


def _shipped_rank_profiles() -> list[str]:
    schema = json.loads(
        (
            Path(__file__).resolve().parents[3]
            / "configs"
            / "schemas"
            / f"{VIDEO_SCHEMA}_schema.json"
        ).read_text()
    )
    return [profile["name"] for profile in schema["rank_profiles"]]


def _default_ranking_backend(vespa_instance, config_manager, schema_loader, port=None):
    """A backend whose profiles share the seeded schema and differ only in
    ``default_ranking``."""
    base = get_config(tenant_id=TENANT_ID, config_manager=config_manager).get(
        "backend", {}
    )["profiles"][PROFILE_NAME]
    return VespaSearchBackend(
        config={
            "url": "http://localhost",
            "port": port or vespa_instance["http_port"],
            "profiles": {
                RANKED_FLOAT: {**base, "default_ranking": "float_binary"},
                RANKED_BINARY: {**base, "default_ranking": "binary_binary"},
                UNRANKED: {k: v for k, v in base.items() if k != "default_ranking"},
                MISRANKED: {**base, "default_ranking": "acoustic_similarity"},
            },
            "default_profiles": {},
        },
        config_manager=config_manager,
        schema_loader=schema_loader,
        is_schema_deployed=DeployedSchemaNames(config_manager),
    )


def _owned_order(results) -> list[str]:
    owned = set(FLOAT_ORDER)
    return [
        r.document.metadata["source_id"]
        for r in results
        if r.document.metadata["source_id"] in owned
    ]


def _query(profile: str, **extra) -> dict:
    return {
        "query": "",
        "type": "video",
        "profile": profile,
        "top_k": 50,
        "tenant_id": TENANT_ID,
        "query_embeddings": RANKING_QUERY,
        **extra,
    }


@pytest.mark.integration
@pytest.mark.requires_vespa
class TestProfileDefaultRanking:
    """A search naming no strategy ranks with its profile's ``default_ranking``.

    The corpus orders one way under the float rank profile and the opposite
    way under the binary one, so the order returned names the ranking used.
    """

    @pytest.fixture(scope="class")
    def backend(self, vespa_instance, config_manager, schema_loader):
        return _default_ranking_backend(vespa_instance, config_manager, schema_loader)

    @pytest.mark.parametrize(
        ("profile", "ranking", "order"),
        [
            (RANKED_FLOAT, "float_binary", FLOAT_ORDER),
            (RANKED_BINARY, "binary_binary", BINARY_ORDER),
        ],
    )
    def test_an_unnamed_strategy_ranks_with_the_profile_default(
        self, backend, phased_default_ranking_corpus, profile, ranking, order
    ):
        results = backend.search(_query(profile))

        assert results.ranking_strategy == ranking
        assert _owned_order(results) == order

    def test_a_named_strategy_wins_over_the_profile_default(
        self, backend, phased_default_ranking_corpus
    ):
        results = backend.search(_query(RANKED_BINARY, strategy="float_binary"))

        assert results.ranking_strategy == "float_binary"
        assert _owned_order(results) == FLOAT_ORDER

    @pytest.mark.parametrize(
        ("query", "message"),
        [
            (
                _query(UNRANKED),
                f"Profile '{UNRANKED}' declares no default_ranking; name a "
                f"strategy. Available strategies: {_shipped_rank_profiles()}",
            ),
            (
                _query(MISRANKED),
                f"default_ranking 'acoustic_similarity' of profile '{MISRANKED}' "
                "is not one of its strategies. Available strategies: "
                f"{_shipped_rank_profiles()}",
            ),
            (
                _query(RANKED_FLOAT, strategy="acoustic_similarity"),
                "Requested strategy 'acoustic_similarity' not found in profile "
                f"'{RANKED_FLOAT}'. Available strategies: {_shipped_rank_profiles()}",
            ),
        ],
        ids=["no-default", "default-not-in-schema", "requested-not-in-schema"],
    )
    def test_a_ranking_the_schema_lacks_is_refused(
        self, backend, phased_default_ranking_corpus, query, message
    ):
        with pytest.raises(RankingUnavailableError) as refused:
            backend.search(query)

        assert str(refused.value) == message

    def test_concurrent_searches_each_rank_with_their_own_profile_default(
        self, backend, phased_default_ranking_corpus
    ):
        searches = 16
        barrier = threading.Barrier(searches)
        expected = {RANKED_FLOAT: FLOAT_ORDER, RANKED_BINARY: BINARY_ORDER}
        profiles = [RANKED_FLOAT, RANKED_BINARY] * (searches // 2)

        def search(profile: str) -> tuple[str, str, list[str]]:
            barrier.wait(timeout=30)
            results = backend.search(_query(profile))
            return profile, results.ranking_strategy, _owned_order(results)

        with ThreadPoolExecutor(max_workers=searches) as pool:
            answers = list(pool.map(search, profiles))

        assert answers == [
            (
                profile,
                "float_binary" if profile == RANKED_FLOAT else "binary_binary",
                expected[profile],
            )
            for profile in profiles
        ]

    def test_an_unreachable_backend_raises_instead_of_answering_empty(
        self, vespa_instance, config_manager, schema_loader
    ):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            dead_port = probe.getsockname()[1]
        backend = _default_ranking_backend(
            vespa_instance, config_manager, schema_loader, port=dead_port
        )

        with pytest.raises(Exception) as failure:
            backend.search(_query(RANKED_FLOAT))

        assert (type(failure.value).__name__, str(failure.value)) == (
            "ConnectError",
            f"error sending request for url (http://localhost:{dead_port}/search/)",
        )


@pytest.mark.integration
@pytest.mark.requires_vespa
class TestDefaultPhasedRanking:
    """The default rank profile must rerank on the float phase."""

    def test_default_returns_float_rerank_order(
        self,
        search_backend,
        phased_default_ranking_corpus,
    ):
        results = search_backend.search(
            {
                "query": "",
                "type": "video",
                "profile": PROFILE_NAME,
                "strategy": "default",
                "top_k": 50,
                "tenant_id": TENANT_ID,
                "query_embeddings": RANKING_QUERY,
            }
        )

        # The tenant also holds the corpora the other tests in this module
        # seed, so pin the float-rerank order across this fixture's own docs.
        owned = set(phased_default_ranking_corpus)
        assert [
            r.document.metadata["source_id"]
            for r in results
            if r.document.metadata["source_id"] in owned
        ] == phased_default_ranking_corpus


@pytest.mark.integration
@pytest.mark.requires_vespa
@pytest.mark.colpali
class TestSourceGranularityCollapse:
    """Source granularity keeps only the best document per source."""

    def test_source_granularity_returns_distinct_sources(
        self, source_collapse_search_backend, seeded_source_collapse_corpus
    ):
        query_embeddings = _manual_embedding(
            1.0,
            1.0,
            schema_tensor_dim(SOURCE_COLLAPSE_SCHEMA_NAME, "embedding"),
        )

        results = source_collapse_search_backend.search(
            {
                "query": "",
                "type": "video",
                "profile": SOURCE_COLLAPSE_PROFILE_NAME,
                "strategy": "float_float",
                "top_k": 10,
                "tenant_id": SOURCE_COLLAPSE_TENANT_ID,
                "query_embeddings": query_embeddings,
                "result_granularity": "source",
            }
        )

        assert len(results) == 10, [r.document.id for r in results]
        assert len({r.document.metadata["source_id"] for r in results}) == 10, [
            r.document.metadata["source_id"] for r in results
        ]
        assert [r.score for r in results] == sorted(
            (r.score for r in results), reverse=True
        )
        assert [r.document.metadata["source_id"] for r in results] == [
            "collapse_big_source",
            "collapse_other_source_00",
            "collapse_other_source_02",
            "collapse_other_source_04",
            "collapse_other_source_05",
            "collapse_other_source_07",
            "collapse_other_source_01",
            "collapse_other_source_03",
            "collapse_other_source_06",
            "collapse_other_source_08",
        ]
        assert [r.document.id for r in results] == [
            "collapse_big_source_doc_00",
            "collapse_other_source_doc_00",
            "collapse_other_source_doc_02",
            "collapse_other_source_doc_04",
            "collapse_other_source_doc_05",
            "collapse_other_source_doc_07",
            "collapse_other_source_doc_01",
            "collapse_other_source_doc_03",
            "collapse_other_source_doc_06",
            "collapse_other_source_doc_08",
        ]
        assert results[0].segments_in_window == 50
        assert [segment["document_id"] for segment in results[0].matched_segments] == [
            f"collapse_big_source_doc_{i:02d}" for i in range(4)
        ]
        assert all(
            set(segment) == {"document_id", "score", "start_time", "end_time"}
            for segment in results[0].matched_segments
        )
        for result, expected_source_id, expected_doc_id in zip(
            results[1:],
            [
                "collapse_other_source_00",
                "collapse_other_source_02",
                "collapse_other_source_04",
                "collapse_other_source_05",
                "collapse_other_source_07",
                "collapse_other_source_01",
                "collapse_other_source_03",
                "collapse_other_source_06",
                "collapse_other_source_08",
            ],
            [
                "collapse_other_source_doc_00",
                "collapse_other_source_doc_02",
                "collapse_other_source_doc_04",
                "collapse_other_source_doc_05",
                "collapse_other_source_doc_07",
                "collapse_other_source_doc_01",
                "collapse_other_source_doc_03",
                "collapse_other_source_doc_06",
                "collapse_other_source_doc_08",
            ],
        ):
            assert result.document.metadata["source_id"] == expected_source_id
            assert result.document.id == expected_doc_id
            assert result.segments_in_window == 1
            assert result.matched_segments == [
                {
                    "document_id": result.document.id,
                    "score": result.score,
                    "start_time": 0.0,
                    "end_time": 5.0,
                }
            ]

    def test_segment_granularity_keeps_every_document(
        self, source_collapse_search_backend, seeded_source_collapse_corpus
    ):
        query_embeddings = _manual_embedding(
            1.0,
            1.0,
            schema_tensor_dim(SOURCE_COLLAPSE_SCHEMA_NAME, "embedding"),
        )

        results = source_collapse_search_backend.search(
            {
                "query": "",
                "type": "video",
                "profile": SOURCE_COLLAPSE_PROFILE_NAME,
                "strategy": "float_float",
                "top_k": 10,
                "tenant_id": SOURCE_COLLAPSE_TENANT_ID,
                "query_embeddings": query_embeddings,
                "result_granularity": "segment",
            }
        )

        assert len(results) == 10
        assert [r.document.id for r in results] == [
            f"collapse_big_source_doc_{i:02d}" for i in range(10)
        ]
        assert {r.document.metadata["source_id"] for r in results} == {
            "collapse_big_source"
        }
