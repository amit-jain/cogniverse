"""
Ensemble search over three profiles, against Vespa and the served embedder.

The profiles are three names for one deployed schema holding two ingested
videos. The real-data tests embed the query, search every profile and fuse;
the fusion-order and failed-profile tests script what each profile returns.
"""

import logging
import time
from pathlib import Path

import pytest

from cogniverse_agents.search_agent import SearchInput

logger = logging.getLogger(__name__)

# The two ingested videos: a discus throw inside its cage, and a man laying
# and lighting a wood fire.
DISCUS = "v_-6dz6tBH77I"
CAMPFIRE = "v_-D1gdv_gQyw"

# Ingestion embeds through the profile's inference_services.embedding
# service; EmbeddingGemma 2, which these profiles pin, is served only there, so
# the endpoint must be provisioned or every document fails to embed.
pytestmark = [pytest.mark.requires_inference("vllm_omni_embed")]


@pytest.fixture(scope="module")
def ensemble_system_setup():
    """
    Module-scoped setup for ensemble search system test.

    Deploys multiple Vespa profiles with different schemas and ingests test data.
    """
    from cogniverse_core.registries.backend_registry import get_backend_registry
    from cogniverse_foundation.config.manager import ConfigManager
    from tests.system.vespa_test_manager import VespaTestManager

    # Clear singletons
    registry = get_backend_registry()
    if hasattr(registry, "_backend_instances"):
        registry._backend_instances.clear()
    if hasattr(ConfigManager, "_instance"):
        ConfigManager._instance = None

    # Create manager
    manager = VespaTestManager(app_name="ensemble-e2e")

    try:
        # Setup Vespa
        logger.info("📦 Setting up Vespa container...")
        if not manager.full_setup():
            pytest.fail(
                "VespaTestManager.full_setup() failed — see the printed "
                "step that returned False (application directory, deploy, "
                "or video ingestion, which needs the profile's embedding "
                "inference service reachable)"
            )
        ensemble_http_port = manager.http_port
        ensemble_config_port = manager.config_port

        logger.info(f"✅ Vespa ready at http://localhost:{ensemble_http_port}")

        # The ensemble runs over the profiles the test tenant's config serves;
        # every leg's backend search reaches the one deployed schema.
        schema_name = manager.default_test_schema
        profiles = {
            name: {"schema": schema_name} for name in manager.get_deployed_profiles()
        }
        assert len(profiles) == 3, sorted(profiles)

        yield {
            "http_port": ensemble_http_port,
            "config_port": ensemble_config_port,
            "base_url": f"http://localhost:{ensemble_http_port}",
            "manager": manager,
            "profiles": profiles,
            "config_manager": manager.config_manager,
        }

    finally:
        logger.info("🧹 Tearing down ensemble E2E test...")
        manager.cleanup()

        # Clear singletons
        try:
            registry = get_backend_registry()
            if hasattr(registry, "_backend_instances"):
                registry._backend_instances.clear()
            if hasattr(ConfigManager, "_instance"):
                ConfigManager._instance = None
            logger.info("✅ Cleared singleton state")
        except Exception as e:
            logger.warning(f"⚠️  Error clearing state: {e}")


@pytest.fixture
def ensemble_search_agent(ensemble_system_setup):
    """Create SearchAgent with ensemble configuration"""
    from cogniverse_agents.search_agent import SearchAgent, SearchAgentDeps
    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader

    vespa_http_port = ensemble_system_setup["http_port"]
    vespa_config_port = ensemble_system_setup["config_port"]
    vespa_url = "http://localhost"
    config_manager = ensemble_system_setup["config_manager"]
    profiles = ensemble_system_setup["profiles"]

    schema_loader = FilesystemSchemaLoader(base_path=Path("configs/schemas"))

    search_deps = SearchAgentDeps(
        backend_url=vespa_url,
        backend_port=vespa_http_port,
        backend_config_port=vespa_config_port,
        profile=list(profiles.values())[0]["schema"],
    )
    agent = SearchAgent(
        deps=search_deps,
        schema_loader=schema_loader,
        config_manager=config_manager,
        port=8017,
    )

    return agent, profiles


@pytest.mark.system
@pytest.mark.slow
@pytest.mark.e2e
class TestEnsembleSearchEndToEnd:
    """COMPREHENSIVE end-to-end system tests for ensemble search"""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("query", "first", "second"),
        [
            ("a man throwing a discus on a field", DISCUS, CAMPFIRE),
            ("a man building a fire with sticks and logs", CAMPFIRE, DISCUS),
        ],
        ids=["discus", "campfire"],
    )
    async def test_e2e_ensemble_search_with_real_data(
        self, ensemble_search_agent, query, first, second
    ):
        """Three profiles embed the query, search the ingested videos and fuse:
        the video the query describes comes first, from every profile."""
        agent, profiles = ensemble_search_agent
        names = list(profiles)

        result = await agent._process_impl(
            SearchInput(
                query=query,
                tenant_id="test_tenant",
                profiles=names,
                top_k=5,
                rrf_k=60,
            )
        )

        assert result.search_mode == "ensemble"
        assert result.profiles == names
        assert result.degraded_profiles == []
        assert [
            (
                r["id"],
                r["metadata"]["source_id"],
                r["profile_ranks"],
                r["num_profiles"],
            )
            for r in result.results
        ] == [
            (f"{first}_seg_0", first, {name: 0 for name in names}, 3),
            (f"{second}_seg_0", second, {name: 1 for name in names}, 3),
        ]
        assert [r["rrf_score"] for r in result.results] == pytest.approx(
            [3 / 60, 3 / 61], abs=1e-12
        )
        # The profiles read one schema, so each scores a video the same.
        for r in result.results:
            assert r["profile_scores"] == {name: r["score"] for name in names}
        assert [r for r in result.results if "rrf_score" in r["metadata"]] == []
        assert result.total_results == 2

    @pytest.mark.asyncio
    async def test_e2e_ensemble_latency_requirement(self, ensemble_search_agent):
        """Three searches, each embedding its query, average under a second
        and each finds the video it describes."""
        agent, profiles = ensemble_search_agent
        found, latencies = [], []

        for query in (
            "an athlete spinning inside a throwing cage",
            "lighting a campfire outdoors",
            "a discus thrower at a track meet",
        ):
            started = time.monotonic()
            result = await agent._process_impl(
                SearchInput(
                    query=query,
                    tenant_id="test_tenant",
                    profiles=list(profiles),
                    top_k=10,
                    rrf_k=60,
                )
            )
            latencies.append((time.monotonic() - started) * 1000)
            assert result.degraded_profiles == []
            found.append([r["metadata"]["source_id"] for r in result.results])

        assert found == [[DISCUS, CAMPFIRE], [CAMPFIRE, DISCUS], [DISCUS, CAMPFIRE]]
        average = sum(latencies) / len(latencies)
        assert average < 1000, f"average {average:.0f} ms over {latencies}"

    @pytest.mark.asyncio
    async def test_e2e_ensemble_result_quality(self, ensemble_search_agent):
        """
        Fusion ranks a video found by more profiles higher, over scripted
        per-profile results.
        """
        agent, profiles = ensemble_search_agent

        from unittest.mock import Mock, patch

        import numpy as np

        # Create mock that simulates realistic profile-specific results
        first_profile, second_profile, _ = profiles
        original_search = agent._get_backend().search

        def realistic_profile_search(query_dict):
            """Simulate different profiles returning overlapping results"""
            profile = query_dict.get("profile")

            # Simulate profile-specific result patterns
            if profile == first_profile:
                return _create_mock_search_results(
                    [
                        ("test_video_0", 0.95),
                        ("test_video_1", 0.90),
                        ("test_video_2", 0.85),
                    ]
                )
            elif profile == second_profile:
                return _create_mock_search_results(
                    [
                        ("test_video_1", 0.92),  # Overlap with the first
                        ("test_video_3", 0.88),
                        ("test_video_0", 0.80),  # Overlap with the first
                    ]
                )
            else:  # third profile
                return _create_mock_search_results(
                    [
                        ("test_video_4", 0.93),
                        ("test_video_1", 0.87),  # Overlap with both
                        ("test_video_5", 0.82),
                    ]
                )

        agent._get_backend().search = realistic_profile_search

        def mock_create_encoder(profile_name, model_name, config=None):
            encoder = Mock()
            encoder.encode = Mock(return_value=np.random.rand(768))
            return encoder

        try:
            with patch(
                "cogniverse_core.query.encoders.QueryEncoderFactory.create_encoder",
                side_effect=mock_create_encoder,
            ):
                result = await agent._process_impl(
                    SearchInput(
                        query="test query for quality",
                        tenant_id="test_tenant",
                        profiles=list(profiles.keys()),
                        top_k=10,
                        rrf_k=60,
                    )
                )

            first, second, third = profiles
            ranked = [
                (r["id"], r["profile_ranks"], r["num_profiles"]) for r in result.results
            ]
            # Found by all three, then by two, then by one: in rank order.
            assert ranked[:4] == [
                ("test_video_1", {first: 1, second: 0, third: 1}, 3),
                ("test_video_0", {first: 0, second: 2}, 2),
                ("test_video_4", {third: 0}, 1),
                ("test_video_3", {second: 1}, 1),
            ]
            # Two videos third in one profile each tie.
            assert sorted(ranked[4:]) == [
                ("test_video_2", {first: 2}, 1),
                ("test_video_5", {third: 2}, 1),
            ]
            assert [r["rrf_score"] for r in result.results] == pytest.approx(
                [
                    1 / 61 + 1 / 60 + 1 / 61,
                    1 / 60 + 1 / 62,
                    1 / 60,
                    1 / 61,
                    1 / 62,
                    1 / 62,
                ],
                abs=1e-12,
            )
            assert result.degraded_profiles == []
            assert result.total_results == 6

        finally:
            agent._get_backend().search = original_search

    @pytest.mark.asyncio
    async def test_e2e_ensemble_error_recovery(self, ensemble_search_agent):
        """
        E2E TEST: Validate graceful degradation when one profile fails

        Real-world scenario: one embedding model fails or times out
        """
        agent, profiles = ensemble_search_agent

        from unittest.mock import Mock, patch

        import numpy as np

        failing_profile = list(profiles)[1]
        original_search = agent._get_backend().search

        def failing_profile_search(query_dict):
            """Simulate one profile failing"""
            profile = query_dict.get("profile")

            if profile == failing_profile:
                raise Exception(f"{failing_profile} unavailable")

            # Other profiles succeed
            return _create_mock_search_results(
                [
                    ("test_video_0", 0.9),
                    ("test_video_1", 0.8),
                ]
            )

        agent._get_backend().search = failing_profile_search

        def mock_create_encoder(profile_name, model_name, config=None):
            encoder = Mock()
            encoder.encode = Mock(return_value=np.random.rand(768))
            return encoder

        try:
            with patch(
                "cogniverse_core.query.encoders.QueryEncoderFactory.create_encoder",
                side_effect=mock_create_encoder,
            ):
                result = await agent._process_impl(
                    SearchInput(
                        query="test query with failure",
                        tenant_id="test_tenant",
                        profiles=list(profiles.keys()),
                        top_k=10,
                        rrf_k=60,
                    )
                )

            # The failed leg is reported degraded; the two that ran fuse.
            served = [name for name in profiles if name != failing_profile]
            assert result.search_mode == "ensemble"
            assert result.profiles == served
            assert result.degraded_profiles == [
                {"profile": failing_profile, "reason": "search_failed"}
            ]
            assert [
                (r["id"], r["rrf_score"], r["profile_ranks"], r["num_profiles"])
                for r in result.results
            ] == [
                ("test_video_0", 2 / 60, {name: 0 for name in served}, 2),
                ("test_video_1", 2 / 61, {name: 1 for name in served}, 2),
            ]
            assert result.total_results == 2

        finally:
            agent._get_backend().search = original_search


def _create_mock_search_results(doc_scores):
    """SearchResult stand-ins carrying the source_id the Vespa backend stamps
    on every hit, which the ensemble fuses source-granular legs on."""
    from unittest.mock import Mock

    results = []
    for doc_id, score in doc_scores:
        result = Mock()
        result.document = Mock()
        result.document.id = doc_id
        result.document.metadata = {
            "doc_id": doc_id,
            "source_id": doc_id,
            "title": f"Title for {doc_id}",
        }
        result.score = score
        results.append(result)

    return results
