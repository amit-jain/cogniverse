"""Unit tests for the image search agent.

A single-vector photo profile is searched through the shared search backend;
ColPali's patch profile is searched by the agent's own MaxSim query, whose
tests carry the ``colpali`` marker.
"""

import asyncio
import copy
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, PropertyMock, call, patch

import numpy as np
import pytest
from PIL import Image

from cogniverse_agents.image_search_agent import (
    ImageResult,
    ImageSearchAgent,
    ImageSearchDeps,
)
from cogniverse_agents.search.vespa_query import MAXSIM_RANKING_INPUTS
from cogniverse_core.query.encoders import QueryEncoderFactory
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_vespa.search_backend import FLOAT_BINARY_SIMILARITY_FEATURE
from tests.fixtures.colpali_opt_in import COLPALI_PROFILES
from tests.fixtures.shipped_config import shipped_profiles_config
from tests.utils.vespa_test_helpers import schemas_with_budgets

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


def _memory_config_manager():
    """The ConfigManager the runtime binds into this agent, over an in-memory store."""
    from cogniverse_foundation.config.manager import ConfigManager
    from tests.utils.memory_store import InMemoryConfigStore

    store = InMemoryConfigStore()
    store.initialize()
    return ConfigManager(store=store)


def _bind_metadata_backend(monkeypatch, agent, backend):
    """Bind ``backend`` as the metadata backend core resolves, and give the
    bare agent the config manager and schema loader it resolves with.

    Returns the (config_manager, schema_loader) pairs each resolution named.
    """
    config_manager = _memory_config_manager()
    schema_loader = FilesystemSchemaLoader(Path("configs/schemas"))
    agent._config_manager = config_manager
    agent.schema_loader = schema_loader
    resolved = []

    def resolve(registry, requested_config_manager, requested_schema_loader):
        resolved.append(
            (
                requested_config_manager is config_manager,
                requested_schema_loader is schema_loader,
            )
        )
        return backend

    monkeypatch.setattr(BackendRegistry, "get_metadata_backend", resolve)
    return resolved


_CONFIG = json.loads(Path("configs/config.json").read_text())
(_COLPALI_IMAGE,) = {p for p in COLPALI_PROFILES if p.startswith("image_")}
_COLPALI_URL = "http://sentinel-colpali:8000"
_OMNI_URL = "http://sentinel-omni:8000"


class _MergedConfig:
    """ConfigUtils shape create_encoder consumes: .get('backend') + urls."""

    def __init__(self, urls):
        self.inference_service_urls = dict(urls)

    def get(self, key, default=None):
        return _CONFIG.get(key, default)


def _colpali_agent(**deps) -> ImageSearchAgent:
    """The agent production builds for a tenant on the ColPali photo profile."""
    return ImageSearchAgent(
        deps=ImageSearchDeps(
            tenant_id="acme:acme",
            vespa_endpoint="http://vespa:8080",
            image_profile=_COLPALI_IMAGE,
            image_schema=_COLPALI_IMAGE,
            **deps,
        )
    )


class TestImageSearchAgent:
    """What the agent does whichever photo profile the tenant is on."""

    PROFILE = "image_embeddinggemma2_sv"
    SERVICE_URL = {"vllm_omni_embed": _OMNI_URL}
    ENCODER = "EmbeddingGemma2QueryEncoder"

    @staticmethod
    def _encoder_endpoint(encoder) -> str:
        return encoder.inference_service_url

    def setup_method(self):
        """Set up test fixtures"""
        QueryEncoderFactory._encoder_cache.clear()
        self._schema_backend = MagicMock()
        self._schema_backend.schema_exists = MagicMock(return_value=True)
        self._schema_loader = FilesystemSchemaLoader(Path("configs/schemas"))
        self._config_manager = _memory_config_manager()
        self._schema_backend_patch = patch.object(
            BackendRegistry,
            "get_metadata_backend",
            return_value=self._schema_backend,
        )
        self._resolve_metadata_backend = self._schema_backend_patch.start()
        self.agent = ImageSearchAgent(
            deps=ImageSearchDeps(
                tenant_id="test_tenant",
                vespa_endpoint="http://localhost:8080",
                image_profile=self.PROFILE,
                image_schema=self.PROFILE,
                encoder_config=_MergedConfig(self.SERVICE_URL),
                config_manager=self._config_manager,
                schema_loader=self._schema_loader,
            ),
            port=8005,
        )

    def teardown_method(self):
        QueryEncoderFactory._encoder_cache.clear()
        self._schema_backend_patch.stop()

    def test_initialization(self):
        """Test agent initialization"""
        # Construction must produce the right deferred-load state — the
        # private fields are the contract the lazy loader depends on.
        assert self.agent._query_encoder is None  # Lazy loaded
        assert self.agent._vespa_endpoint == "http://localhost:8080"

    def test_visual_model_comes_only_from_the_image_profile(self):
        """The agent has no in-process model path: the model it encodes with is
        the image profile's embedding_model, served by that profile's sidecar,
        and neither the deps nor the agent carry a separate model name."""
        assert self.agent._image_profile == self.PROFILE
        profile = _CONFIG["backend"]["profiles"][self.PROFILE]
        encoder = self.agent.query_encoder

        assert type(encoder).__name__ == self.ENCODER
        assert encoder.model_name == profile["embedding_model"]
        assert self._encoder_endpoint(encoder) in self.SERVICE_URL.values()
        assert "colpali_model" not in ImageSearchDeps.model_fields
        assert [
            name
            for name in ("colpali_model", "colpali_processor")
            if hasattr(ImageSearchAgent, name)
        ] == []

    @pytest.mark.asyncio
    async def test_search_images_returns_empty_when_schema_missing(self):
        self._schema_backend.schema_exists.return_value = False
        self.agent._query_encoder = MagicMock(
            encode=MagicMock(side_effect=AssertionError("query encoder should not run"))
        )

        results = await self.agent.search_images(
            query="red car", search_mode="semantic", limit=20
        )

        assert results == []
        assert self._schema_backend.schema_exists.call_args_list == [
            call(self.PROFILE, tenant_id="test_tenant")
        ]
        assert self._resolve_metadata_backend.call_args_list == [
            call(self._config_manager, self._schema_loader)
        ]
        self.agent._query_encoder.encode.assert_not_called()

    @pytest.mark.asyncio
    async def test_search_images_raises_when_schema_lookup_fails(self):
        self._schema_backend.schema_exists.side_effect = RuntimeError(
            "schema registry unavailable"
        )
        self.agent._query_encoder = MagicMock(
            encode=MagicMock(side_effect=AssertionError("query encoder should not run"))
        )

        with pytest.raises(RuntimeError, match="schema registry unavailable"):
            await self.agent.search_images(
                query="red car", search_mode="semantic", limit=20
            )

        assert self._schema_backend.schema_exists.call_args_list == [
            call(self.PROFILE, tenant_id="test_tenant")
        ]
        self.agent._query_encoder.encode.assert_not_called()

    def test_encode_image_delegates_to_query_encoder(self):
        """_encode_image runs the query image through the deployed encoder
        (query_encoder.encode_image) — the same model that embeds images at
        ingest — not a separately-loaded local model."""
        fake_emb = np.random.randn(37, 320).astype(np.float32)
        seen = {}

        def fake_encode_image(image):
            seen["image"] = image
            return fake_emb

        self.agent._query_encoder = SimpleNamespace(encode_image=fake_encode_image)
        image = Image.new("RGB", (100, 100))
        out = self.agent._encode_image(image)

        assert out is fake_emb
        assert seen["image"] is image

    @pytest.mark.asyncio
    async def test_search_by_image_decodes_bytes_and_searches(self):
        """search_by_image decodes real PNG bytes to the correct image and
        searches with the vector the deployed encoder gives it."""
        import io

        vector = np.linspace(-1.0, 1.0, 768, dtype=np.float32)
        seen = {}

        def _enc(image):
            seen["size"] = image.size
            seen["pixel"] = image.getpixel((0, 0))
            return vector

        self.agent._query_encoder = SimpleNamespace(encode_image=_enc)
        backend = _RecordingBackend([])
        self.agent._get_backend = lambda: backend

        buf = io.BytesIO()
        Image.new("RGB", (64, 48), color=(10, 20, 30)).save(buf, format="PNG")
        assert await self.agent.search_by_image(buf.getvalue(), limit=5) == []

        assert seen == {"size": (64, 48), "pixel": (10, 20, 30)}
        [query] = backend.queries
        assert query["query_embeddings"] is vector
        assert (query["profile"], query["top_k"]) == (self.PROFILE, 5)

    @pytest.mark.asyncio
    async def test_search_by_image_rejects_empty_bytes(self):
        with pytest.raises(ValueError, match="empty image bytes"):
            await self.agent.search_by_image(b"", limit=5)

    @pytest.mark.asyncio
    async def test_search_by_image_rejects_undecodable_bytes(self):
        with pytest.raises(ValueError, match="Could not decode query image"):
            await self.agent.search_by_image(b"not a real image", limit=5)

    @pytest.mark.asyncio
    async def test_dspy_to_a2a_output(self):
        """Test DSPy output to A2A format conversion"""
        # Create sample results
        results = [
            ImageResult(
                image_id="img_001",
                image_url="http://example.com/img1.jpg",
                title="Test Image",
                description="A test image",
                relevance_score=0.95,
                detected_objects=["car", "road"],
                detected_scenes=["outdoor"],
            )
        ]

        # Convert to A2A output
        a2a_output = self.agent._dspy_to_a2a_output({"results": results, "count": 1})

        # Verify format
        assert a2a_output["status"] == "success"
        assert a2a_output["result_type"] == "image_search_results"
        assert a2a_output["count"] == 1
        assert len(a2a_output["results"]) == 1
        assert a2a_output["results"][0]["image_id"] == "img_001"

    def test_get_agent_skills(self):
        """Test agent skills definition"""
        skills = self.agent._get_agent_skills()

        # Verify skills
        assert len(skills) >= 2
        skill_names = [s["name"] for s in skills]
        assert "search_images" in skill_names
        assert "find_similar_images" in skill_names


@pytest.mark.colpali
class TestColPaliImageSearch(TestImageSearchAgent):
    """The same agent for a tenant whose photos are on ColPali: it sends its
    own MaxSim query over the photos' patches."""

    PROFILE = "image_colpali_mv"
    SERVICE_URL = {"vllm_colpali": _COLPALI_URL}
    ENCODER = "ColPaliFamilyQueryEncoder"

    @staticmethod
    def _encoder_endpoint(encoder) -> str:
        return encoder._remote_client.endpoint_url

    def test_query_encoder_routes_through_deployed_sidecar(self):
        """The encoder must resolve through QueryEncoderFactory so the image
        profile's declared sidecar is used — not a bare local ColPali load that
        raises "remote-only" for the ColQwen model in every deployment."""
        encoder = self.agent.query_encoder

        # Remote mode: a RemoteInferenceClient pointed at the configured URL,
        # never a locally loaded model.
        assert encoder._remote_client is not None
        assert encoder._remote_client.endpoint_url == _COLPALI_URL

    @pytest.mark.asyncio
    @patch.object(ImageSearchAgent, "query_encoder", new_callable=PropertyMock)
    @patch("requests.post")
    async def test_search_images_semantic(self, mock_post, mock_query_encoder):
        """Test semantic image search using ColPali"""
        # Mock query encoder
        mock_encoder = MagicMock()
        mock_embedding = np.random.randn(1024, 320)
        mock_encoder.encode.return_value = mock_embedding
        mock_query_encoder.return_value = mock_encoder

        # Mock Vespa response
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "root": {
                "children": [
                    {
                        "relevance": 0.95,
                        "fields": {
                            "image_id": "img_001",
                            "source_url": "http://example.com/img1.jpg",
                            "image_title": "Test Image 1",
                            "image_description": "A red car",
                            "detected_objects": ["car"],
                            "detected_scenes": ["outdoor"],
                        },
                    }
                ]
            }
        }
        mock_post.return_value = mock_response

        # Execute search
        results = await self.agent.search_images(
            query="red car", search_mode="semantic", limit=20
        )

        # Verify results
        assert len(results) == 1
        assert results[0].image_id == "img_001"
        assert results[0].title == "Test Image 1"
        assert results[0].description == "A red car"
        assert results[0].relevance_score == 0.95

        # Verify the query matches the deployed image schema's contract.
        mock_post.assert_called_once()
        params = mock_post.call_args.kwargs["json"]
        # Tenant-scoped deployed schema, not the non-existent image_content.
        assert "image_colpali_mv_test_tenant_test_tenant" in params["yql"]
        assert "image_content" not in params["yql"]
        # Semantic ranks with the image profile's default ranking, which reads
        # the float and the packed-binary multi-vector query inputs.
        default = _CONFIG["backend"]["profiles"]["image_colpali_mv"]["default_ranking"]
        assert params["ranking.profile"] == default == "phased"
        assert sorted(k for k in params if k.startswith("input.query")) == [
            "input.query(qt)",
            "input.query(qtb)",
        ]
        # Dict-of-vectors mapped tensors (querytoken{}), not stringified lists.
        qt = params["input.query(qt)"]
        assert isinstance(qt, dict)
        assert len(qt) == 1024  # one entry per ColPali patch token
        assert len(qt["0"]) == 320
        qtb = params["input.query(qtb)"]
        assert len(qtb) == 1024
        assert len(qtb["0"]) == 40  # 320 sign bits packed into 40 bytes
        # The shipped budget of image_colpali_mv's phased ranking.
        assert params["timeout"] == "5.0s"
        assert self._schema_backend.schema_exists.call_args_list == [
            call("image_colpali_mv", tenant_id="test_tenant"),
            call("image_colpali_mv", tenant_id="test_tenant"),
        ]

    @pytest.mark.asyncio
    @patch.object(ImageSearchAgent, "query_encoder", new_callable=PropertyMock)
    @patch("requests.post")
    async def test_search_images_hybrid(self, mock_post, mock_query_encoder):
        """Test hybrid image search (BM25 + ColPali)"""
        # Mock query encoder
        mock_encoder = MagicMock()
        mock_embedding = np.random.randn(1024, 320)
        mock_encoder.encode.return_value = mock_embedding
        mock_query_encoder.return_value = mock_encoder

        # Mock Vespa response
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"root": {"children": []}}
        mock_post.return_value = mock_response

        # Execute search
        await self.agent.search_images(
            query="sports car", search_mode="hybrid", limit=10
        )

        # Hybrid uses the real hybrid rank profile, the float query input, and
        # passes the text query through for the BM25 component.
        params = mock_post.call_args.kwargs["json"]
        assert params["ranking.profile"] == "hybrid_float_bm25"
        assert "input.query(qt)" in params
        assert params["query"] == "sports car"
        # The shipped budget of image_colpali_mv's hybrid_float_bm25 ranking.
        assert params["timeout"] == "2.0s"

    @pytest.mark.asyncio
    @patch("requests.post")
    async def test_find_similar_images(self, mock_post):
        """find_similar_images encodes the reference image through the deployed
        encoder and queries Vespa with the resulting multi-vector."""
        fake_emb = np.random.randn(12, 320).astype(np.float32)
        seen = {}

        def _enc(image):
            seen["image"] = image
            return fake_emb

        self.agent._query_encoder = SimpleNamespace(encode_image=_enc)

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"root": {"children": []}}
        mock_post.return_value = mock_response

        reference_image = Image.new("RGB", (100, 100))
        await self.agent.find_similar_images(reference_image=reference_image, limit=20)

        assert seen["image"] is reference_image
        mock_post.assert_called_once()
        params = mock_post.call_args.kwargs["json"]
        assert params["ranking.profile"] == "phased"
        assert params["yql"] == (
            "select * from image_colpali_mv_test_tenant_test_tenant where true"
        )
        assert sorted(k for k in params if k.startswith("input.query")) == [
            "input.query(qt)",
            "input.query(qtb)",
        ]
        assert len(params["input.query(qt)"]) == 12
        assert "query" not in params
        assert params["timeout"] == "5.0s"
        assert self._schema_backend.schema_exists.call_args_list == [
            call("image_colpali_mv", tenant_id="test_tenant"),
            call("image_colpali_mv", tenant_id="test_tenant"),
        ]

    @pytest.mark.asyncio
    @patch("requests.post")
    async def test_search_by_image_decodes_bytes_and_searches(self, mock_post):
        """search_by_image decodes real PNG bytes to the correct image and runs
        image-to-image search through the encoder + Vespa."""
        import io

        fake_emb = np.random.randn(9, 320).astype(np.float32)
        seen = {}

        def _enc(image):
            seen["size"] = image.size
            return fake_emb

        self.agent._query_encoder = SimpleNamespace(encode_image=_enc)

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"root": {"children": []}}
        mock_post.return_value = mock_response

        buf = io.BytesIO()
        Image.new("RGB", (64, 48), color=(10, 20, 30)).save(buf, format="PNG")
        await self.agent.search_by_image(buf.getvalue(), limit=5)

        assert seen["size"] == (64, 48)
        mock_post.assert_called_once()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@pytest.mark.colpali
class TestImageSearchFilterEscaping:
    """Filter values must be YQL-escaped, not raw single-quote interpolated."""

    @pytest.mark.asyncio
    async def test_filter_value_with_quote_is_escaped(self, monkeypatch):
        from cogniverse_vespa._yql import yql_quote

        agent = _colpali_agent()
        backend = MagicMock()
        backend.schema_exists = MagicMock(return_value=True)
        resolved = _bind_metadata_backend(monkeypatch, agent, backend)

        captured = {}

        class _Resp:
            status_code = 200
            text = ""

            @staticmethod
            def json():
                return {"root": {"children": []}}

        def fake_post(url, json=None, timeout=None):
            captured["yql"] = json["yql"]
            return _Resp()

        monkeypatch.setattr("requests.post", fake_post)

        val = "cat's toy"
        await agent._search_vespa(
            np.zeros((2, 320), dtype=np.float32),
            "",
            "float_float",
            5,
            {"detected_objects": val},
        )

        expected = "contains(detected_objects, " + yql_quote(val) + ")"
        assert expected in captured["yql"]
        assert "'cat's toy'" not in captured["yql"]
        assert backend.schema_exists.call_args_list == [
            call("image_colpali_mv", tenant_id="acme:acme")
        ]
        assert resolved == [(True, True)]


@pytest.mark.colpali
class TestImageSearchEventLoop:
    """_search_vespa must not block the event loop on the Vespa round-trip."""

    @pytest.mark.asyncio
    async def test_search_vespa_offloads_blocking_post(self, monkeypatch):
        """The blocking requests.post runs in a worker thread: a coroutine
        scheduled alongside it must get to run and release it while it is
        in-flight. If the post ran on the loop, the releaser could never run
        and this would deadlock (then TimeoutError)."""
        release = threading.Event()

        class _Resp:
            status_code = 200

            def json(self):
                return {"root": {"children": []}}

        def blocking_post(url, json=None, timeout=None):
            assert release.wait(timeout=5), "event loop was blocked by requests.post"
            return _Resp()

        monkeypatch.setattr("requests.post", blocking_post)

        agent = _colpali_agent()
        backend = MagicMock()
        backend.schema_exists = MagicMock(return_value=True)
        resolved = _bind_metadata_backend(monkeypatch, agent, backend)

        async def releaser():
            await asyncio.sleep(0.05)
            release.set()

        results, _ = await asyncio.wait_for(
            asyncio.gather(
                agent._search_vespa(
                    np.zeros((2, 320), dtype=np.float32), "q", "float_float", 5, None
                ),
                releaser(),
            ),
            timeout=5,
        )
        assert results == []
        assert backend.schema_exists.call_args_list == [
            call("image_colpali_mv", tenant_id="acme:acme")
        ]
        assert resolved == [(True, True)]


@pytest.mark.colpali
@pytest.mark.asyncio
async def test_search_images_offloads_blocking_encode(monkeypatch):
    """The ColPali text-query encode is a blocking HTTP/model call and must run
    in a worker thread like the Vespa search below it — inline on the loop it
    stalls every other coroutine for the whole encode round-trip."""
    release = threading.Event()

    def blocking_encode(query):
        assert release.wait(timeout=5), "event loop was blocked by query encode"
        return np.zeros((2, 320), dtype=np.float32)

    agent = _colpali_agent(encoder_config=shipped_profiles_config())
    agent._query_encoder = SimpleNamespace(encode=blocking_encode)
    backend = MagicMock()
    backend.schema_exists = MagicMock(return_value=True)
    resolved = _bind_metadata_backend(monkeypatch, agent, backend)

    async def fake_search_vespa(**kwargs):
        return []

    agent._search_vespa = fake_search_vespa

    async def releaser():
        await asyncio.sleep(0.05)
        release.set()

    results, _ = await asyncio.wait_for(
        asyncio.gather(agent.search_images("q"), releaser()), timeout=5
    )
    assert results == []
    assert backend.schema_exists.call_args_list == [
        call("image_colpali_mv", tenant_id="acme:acme")
    ]
    assert resolved == [(True, True)]


@pytest.mark.colpali
@pytest.mark.asyncio
async def test_find_similar_images_offloads_blocking_image_encode(monkeypatch):
    """find_similar_images runs the reference image through the ColPali model —
    equally blocking, equally required to leave the event loop responsive."""
    release = threading.Event()

    def blocking_encode_image(image):
        assert release.wait(timeout=5), "event loop was blocked by image encode"
        return np.zeros((2, 320), dtype=np.float32)

    agent = _colpali_agent(encoder_config=shipped_profiles_config())
    agent._encode_image = blocking_encode_image
    backend = MagicMock()
    backend.schema_exists = MagicMock(return_value=True)
    resolved = _bind_metadata_backend(monkeypatch, agent, backend)
    rankings = []

    async def fake_search_vespa(**kwargs):
        rankings.append(kwargs["ranking"])
        return []

    agent._search_vespa = fake_search_vespa

    async def releaser():
        await asyncio.sleep(0.05)
        release.set()

    results, _ = await asyncio.wait_for(
        asyncio.gather(agent.find_similar_images(Image.new("RGB", (2, 2))), releaser()),
        timeout=5,
    )
    assert results == []
    assert rankings == ["phased"]
    assert backend.schema_exists.call_args_list == [
        call("image_colpali_mv", tenant_id="acme:acme")
    ]
    assert resolved == [(True, True)]


@pytest.mark.colpali
class TestImageSearchRanking:
    """A text search ranks with the named mode, else the image profile's
    ``default_ranking``, on the budget the image schema declares for that
    ranking."""

    # A budget for every ranking of the image schema that no other ranking,
    # and no other schema, declares.
    BUDGETS = {ranking: 3.0 + n / 4 for n, ranking in enumerate(MAXSIM_RANKING_INPUTS)}

    def _agent(self, monkeypatch, tmp_path, default_ranking: str) -> tuple:
        config = copy.deepcopy(shipped_profiles_config())
        config["backend"]["profiles"]["image_colpali_mv"]["default_ranking"] = (
            default_ranking
        )
        agent = _colpali_agent(
            encoder_config=config,
            deployed_image_schema=True,
            schema_loader=FilesystemSchemaLoader(
                schemas_with_budgets(tmp_path, {"image_colpali_mv": self.BUDGETS})
            ),
        )
        agent._query_encoder = SimpleNamespace(
            encode=lambda query: np.ones((2, 320), dtype=np.float32)
        )
        sent = []

        class _Resp:
            status_code = 200
            text = ""

            @staticmethod
            def json():
                return {"root": {"children": []}}

        def post(url, json=None, timeout=None):
            sent.append(json)
            return _Resp()

        monkeypatch.setattr("requests.post", post)
        return agent, sent

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("default_ranking", "search_mode", "ranking", "yql", "inputs"),
        [
            (
                "hybrid_binary_bm25",
                None,
                "hybrid_binary_bm25",
                "select * from image_colpali_mv_acme_acme where (true) "
                "and (userQuery() or true)",
                ["input.query(qtb)"],
            ),
            (
                "phased",
                None,
                "phased",
                "select * from image_colpali_mv_acme_acme where true",
                ["input.query(qt)", "input.query(qtb)"],
            ),
            (
                "phased",
                "semantic",
                "phased",
                "select * from image_colpali_mv_acme_acme where true",
                ["input.query(qt)", "input.query(qtb)"],
            ),
            (
                "binary_binary",
                "semantic",
                "binary_binary",
                "select * from image_colpali_mv_acme_acme where true",
                ["input.query(qtb)"],
            ),
            (
                "hybrid_binary_bm25",
                "semantic",
                "hybrid_binary_bm25",
                "select * from image_colpali_mv_acme_acme where (true) "
                "and (userQuery() or true)",
                ["input.query(qtb)"],
            ),
            (
                "phased",
                "hybrid",
                "hybrid_float_bm25",
                "select * from image_colpali_mv_acme_acme where (true) "
                "and (userQuery() or true)",
                ["input.query(qt)"],
            ),
        ],
    )
    async def test_the_search_ranks_with_the_mode_or_the_profile_default(
        self, monkeypatch, tmp_path, default_ranking, search_mode, ranking, yql, inputs
    ):
        agent, sent = self._agent(monkeypatch, tmp_path, default_ranking)

        await agent.search_images("red bicycle", search_mode=search_mode, limit=3)

        [search] = sent
        assert search["ranking.profile"] == ranking
        assert search["yql"] == yql
        assert sorted(k for k in search if k.startswith("input.query")) == inputs
        assert search.get("query") == ("red bicycle" if "userQuery" in yql else None)
        assert search["timeout"] == f"{self.BUDGETS[ranking]}s"

    @pytest.mark.asyncio
    async def test_a_filtered_text_ranking_keeps_the_filter(
        self, monkeypatch, tmp_path
    ):
        agent, sent = self._agent(monkeypatch, tmp_path, "hybrid_float_bm25")

        await agent.search_images(
            "red bicycle", limit=3, visual_filters={"detected_objects": "bicycle"}
        )

        [search] = sent
        assert search["yql"] == (
            "select * from image_colpali_mv_acme_acme where "
            '(contains(detected_objects, "bicycle")) and (userQuery() or true)'
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("default_ranking", "inputs"),
        [
            ("phased", ["input.query(qt)", "input.query(qtb)"]),
            ("binary_binary", ["input.query(qtb)"]),
            ("hybrid_float_bm25", ["input.query(qt)"]),
        ],
    )
    async def test_a_search_by_picture_ranks_with_the_profile_default(
        self, monkeypatch, tmp_path, default_ranking, inputs
    ):
        agent, sent = self._agent(monkeypatch, tmp_path, default_ranking)
        agent._query_encoder = SimpleNamespace(
            encode_image=lambda image: np.ones((5, 320), dtype=np.float32)
        )

        await agent.find_similar_images(Image.new("RGB", (4, 4)), limit=3)

        [search] = sent
        assert search["ranking.profile"] == default_ranking
        assert search["yql"] == "select * from image_colpali_mv_acme_acme where true"
        assert sorted(k for k in search if k.startswith("input.query")) == inputs
        assert "query" not in search
        assert search["timeout"] == f"{self.BUDGETS[default_ranking]}s"

    @pytest.mark.asyncio
    async def test_an_unknown_mode_is_refused_before_any_encode_or_search(
        self, monkeypatch, tmp_path
    ):
        agent, sent = self._agent(monkeypatch, tmp_path, "phased")
        encoded = []
        agent._query_encoder = SimpleNamespace(encode=encoded.append)

        with pytest.raises(ValueError) as refused:
            await agent.search_images("red bicycle", search_mode="acoustic")

        assert str(refused.value) == (
            "Unknown image search mode 'acoustic'; expected one of "
            "['hybrid', 'semantic']"
        )
        assert encoded == []
        assert sent == []


class _RecordingBackend:
    """The shared search backend: records each query it is given and answers
    with ``hits``."""

    def __init__(self, hits):
        self.queries = []
        self.hits = hits

    def search(self, query_dict):
        self.queries.append(dict(query_dict))
        return list(self.hits)


class TestSingleVectorProfile:
    """A single-vector photo profile is searched through the shared search
    backend, on the profile's own rankings."""

    PROFILE = "image_embeddinggemma2_sv"

    def _agent(self, hits=(), **similarity):
        from cogniverse_sdk.document import ContentType, Document, SearchResult

        document = Document(id="tram", content_type=ContentType.IMAGE)
        for key, value in {
            "image_id": "tram",
            "source_url": "s3://corpus/photos/tram.jpg",
            "image_title": "tram photo",
            "image_description": "a red tram on a hill",
        }.items():
            document.add_metadata(key, value)
        agent = ImageSearchAgent(
            deps=ImageSearchDeps(
                tenant_id="acme:photos",
                vespa_endpoint="http://localhost:8080",
                image_profile=self.PROFILE,
                image_schema=self.PROFILE,
                encoder_config=_MergedConfig({}),
                deployed_image_schema=True,
                schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
            )
        )
        backend = _RecordingBackend(
            [SearchResult(document, 0.75, **similarity)] if "tram" in hits else []
        )
        agent._get_backend = lambda: backend
        return agent, backend

    @pytest.mark.asyncio
    async def test_a_text_search_names_the_profile_and_maps_each_hit(self):
        agent, backend = self._agent(hits=("tram",))

        results = await agent.search_images("a red tram", limit=4)

        assert backend.queries == [
            {
                "query": "a red tram",
                "type": "image",
                "profile": self.PROFILE,
                "tenant_id": "acme:photos",
                "top_k": 4,
            }
        ]
        assert [result.model_dump() for result in results] == [
            ImageResult(
                image_id="tram",
                image_url="s3://corpus/photos/tram.jpg",
                title="tram photo",
                description="a red tram on a hill",
                relevance_score=0.75,
            ).model_dump()
        ]

    @pytest.mark.asyncio
    async def test_a_hit_carries_the_similarity_its_ranking_reports(self):
        """With the photo profile's embedding model and the feature that
        measured it, which is what a reply compares it to a video's by."""
        agent, _ = self._agent(
            hits=("tram",),
            similarity=11.4,
            similarity_measure=FLOAT_BINARY_SIMILARITY_FEATURE,
        )

        results = await agent.search_images("a red tram", limit=4)

        assert [result.model_dump() for result in results] == [
            {
                "image_id": "tram",
                "image_url": "s3://corpus/photos/tram.jpg",
                "title": "tram photo",
                "description": "a red tram on a hill",
                "relevance_score": 0.75,
                "similarity": {
                    "model": _CONFIG["backend"]["profiles"][self.PROFILE][
                        "embedding_model"
                    ],
                    "measure": "float_binary_similarity",
                    "value": 11.4,
                },
                "detected_objects": [],
                "detected_scenes": [],
                "metadata": {},
            }
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("by_photo", [False, True], ids=["text", "photo"])
    async def test_a_backend_outage_fails_the_search(self, by_photo):
        """A failed search is an error, never an answer of no photos."""
        agent, backend = self._agent(hits=("tram",))

        def refuse(query_dict):
            raise ConnectionError("search node refused the connection")

        backend.search = refuse
        agent._query_encoder = SimpleNamespace(
            encode_image=lambda image: np.ones(768, dtype=np.float32)
        )
        with pytest.raises(ConnectionError) as failure:
            if by_photo:
                await agent.find_similar_images(Image.new("RGB", (4, 4)))
            else:
                await agent.search_images("a red tram")

        assert str(failure.value) == "search node refused the connection"

    @pytest.mark.asyncio
    async def test_hybrid_ranks_with_the_schemas_one_hybrid_ranking(self):
        agent, backend = self._agent()

        await agent.search_images("a red tram", search_mode="hybrid", limit=4)

        assert [query.get("strategy") for query in backend.queries] == [
            "hybrid_binary_bm25"
        ]

    @pytest.mark.asyncio
    async def test_visual_filters_are_refused_before_any_search(self):
        agent, backend = self._agent()

        with pytest.raises(ValueError) as refused:
            await agent.search_images(
                "a red tram", visual_filters={"detected_objects": "tram"}
            )

        assert str(refused.value) == (
            "Image profile 'image_embeddinggemma2_sv' takes no visual filters; "
            "got ['detected_objects']"
        )
        assert backend.queries == []

    @pytest.mark.asyncio
    async def test_an_unknown_mode_is_refused_before_any_search(self):
        agent, backend = self._agent()

        with pytest.raises(ValueError) as refused:
            await agent.search_images("a red tram", search_mode="acoustic")

        assert str(refused.value) == (
            "Unknown image search mode 'acoustic'; expected one of "
            "['hybrid', 'semantic']"
        )
        assert backend.queries == []

    @pytest.mark.asyncio
    async def test_a_photo_query_sends_the_photos_vector(self):
        agent, backend = self._agent()
        vector = np.linspace(-1.0, 1.0, 768, dtype=np.float32)
        agent._query_encoder = SimpleNamespace(encode_image=lambda image: vector)

        await agent.find_similar_images(Image.new("RGB", (4, 4)), limit=3)

        [query] = backend.queries
        assert {
            key: value for key, value in query.items() if key != "query_embeddings"
        } == {
            "query": "",
            "type": "image",
            "profile": self.PROFILE,
            "tenant_id": "acme:photos",
            "top_k": 3,
        }
        assert query["query_embeddings"] is vector

    @pytest.mark.asyncio
    @pytest.mark.parametrize("by_photo", [False, True], ids=["text", "photo"])
    async def test_the_search_leaves_the_event_loop_free(self, by_photo):
        """The backend's search is a blocking round trip: a coroutine that
        releases it must get to run while it is in flight."""
        release = threading.Event()
        agent, backend = self._agent()
        record = backend.search

        def blocking_search(query_dict):
            assert release.wait(timeout=5), "event loop was blocked by the search"
            return record(query_dict)

        backend.search = blocking_search

        def blocking_encode_image(image):
            assert not release.is_set()
            return np.zeros(768, dtype=np.float32)

        agent._query_encoder = SimpleNamespace(encode_image=blocking_encode_image)

        async def releaser():
            await asyncio.sleep(0.05)
            release.set()

        search = (
            agent.find_similar_images(Image.new("RGB", (4, 4)))
            if by_photo
            else agent.search_images("a red tram")
        )
        results, _ = await asyncio.wait_for(
            asyncio.gather(search, releaser()), timeout=5
        )

        assert results == []
        assert [query["query"] for query in backend.queries] == [
            "" if by_photo else "a red tram"
        ]
