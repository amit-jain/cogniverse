"""
Integration tests for video ingestion with different backends and models.

Tests actual document ingestion with various video processing profiles.
"""

import json
import os
import time
from collections import Counter
from pathlib import Path

import pytest

from cogniverse_foundation.config.utils import create_default_config_manager
from tests.system.vespa_test_manager import VespaTestManager
from tests.utils.markers import (
    skip_heavy_models_in_ci,
    skip_if_ci,
    skip_if_low_memory,
)


@pytest.mark.integration
@pytest.mark.requires_cv2
class TestRealProcessorExtraction:
    """Test real keyframe and chunk extraction with a real video file."""

    @pytest.fixture
    def real_video_path(self, tmp_path):
        """Create a real 5-second video with varying frames using OpenCV."""
        import cv2
        import numpy as np

        video_path = tmp_path / "real_test_video.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = 30
        width, height = 640, 480
        out = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))

        for i in range(fps * 5):
            hue = int((i / (fps * 5)) * 180)
            frame = np.ones((height, width, 3), dtype=np.uint8)
            frame[:, :] = [hue, 255, 255]
            frame = cv2.cvtColor(frame, cv2.COLOR_HSV2BGR)
            out.write(frame)

        out.release()
        return video_path

    def test_keyframe_extraction_with_real_video(self, real_video_path, tmp_path):
        """Test real keyframe extraction from a real video file."""
        import logging

        from cogniverse_runtime.ingestion.processors.keyframe_processor import (
            KeyframeProcessor,
        )

        logger = logging.getLogger("test_keyframe")
        processor = KeyframeProcessor(logger, max_frames=5, threshold=0.8)

        output_dir = tmp_path / "keyframes"
        output_dir.mkdir()

        result = processor.extract_keyframes(real_video_path, output_dir=output_dir)

        assert result["video_id"] == "real_test_video"
        assert "keyframes" in result
        assert len(result["keyframes"]) > 0
        assert "metadata" in result

        for kf in result["keyframes"]:
            assert "timestamp" in kf
            assert "filename" in kf
            assert kf["timestamp"] >= 0.0

        keyframes_dir = Path(result["keyframes_dir"])
        keyframe_files = list(keyframes_dir.glob("*.jpg"))
        assert len(keyframe_files) == len(result["keyframes"]), (
            "Each keyframe should have a corresponding image file on disk"
        )

    @pytest.mark.requires_ffmpeg
    def test_chunk_extraction_with_real_video(self, real_video_path, tmp_path):
        """Test real chunk extraction from a real video file."""
        import logging

        from cogniverse_runtime.ingestion.processors.chunk_processor import (
            ChunkProcessor,
        )

        logger = logging.getLogger("test_chunk")
        processor = ChunkProcessor(logger, chunk_duration=2.0, chunk_overlap=0.0)

        output_dir = tmp_path / "chunks"
        output_dir.mkdir()

        result = processor.extract_chunks(real_video_path, output_dir=output_dir)

        assert result["video_id"] == "real_test_video"
        assert "chunks" in result
        assert len(result["chunks"]) > 0
        assert "metadata" in result

        for chunk in result["chunks"]:
            assert "start_time" in chunk
            assert "end_time" in chunk
            assert chunk["end_time"] > chunk["start_time"]

        chunks_dir = Path(result["chunks_dir"])
        chunk_files = list(chunks_dir.glob("*.mp4"))
        assert len(chunk_files) == len(result["chunks"]), (
            "Each chunk should have a corresponding video file on disk"
        )


def _persist_inference_services(backend_port: int, inference_endpoints) -> None:
    """Persist the services resolved for this test in its Vespa configuration."""
    from cogniverse_foundation.config.manager import ConfigManager
    from cogniverse_foundation.config.unified_config import SystemConfig

    service_urls = json.loads(os.environ.get("INFERENCE_SERVICE_URLS", "{}"))
    config_manager = create_default_config_manager()
    config_manager.set_system_config(
        SystemConfig(
            backend_url="http://localhost",
            backend_port=backend_port,
            inference_service_urls=service_urls,
        )
    )
    stored = ConfigManager(store=config_manager.store).get_system_config()
    assert stored.inference_service_urls == service_urls
    assert {
        service: stored.inference_service_urls.get(service)
        for service in inference_endpoints
    } == {
        service: endpoint.base_url for service, endpoint in inference_endpoints.items()
    }


@pytest.mark.integration
@pytest.mark.requires_vespa
@pytest.mark.requires_inference("clap_embed")
class TestVespaBackendIngestion:
    """Test ingestion with actual Vespa backend."""

    @pytest.fixture(scope="class")
    def vespa_backend(self):
        """
        Start Vespa Docker container (schemas deployed by pipeline, not fixture).

        Note: This fixture ONLY starts the container. Schema deployment happens
        automatically when VideoIngestionPipeline creates backends via BackendRegistry.
        """
        manager = VespaTestManager(app_name="test-ingestion")

        try:
            # Start Vespa container (no schema deployment)
            if not manager.setup_application_directory():
                pytest.fail("Could not create the isolated Vespa application directory")
            if not manager.deploy_test_application():
                pytest.fail("Could not deploy the isolated Vespa application")

            with pytest.MonkeyPatch.context() as environment:
                environment.setenv("BACKEND_URL", "http://localhost")
                environment.setenv("BACKEND_PORT", str(manager.http_port))

                # Materialise a test config.json (per-profile frame-count caps +
                # backend port pointing at the test Vespa) and route the pipeline
                # at it. See ``conftest.materialise_test_pipeline_config`` for
                # rationale; both Vespa fixtures need this or the pipeline talks
                # to localhost:8080 (k3d) and runs 100+ frames per profile.
                from tests.ingestion.integration.conftest import (
                    materialise_test_pipeline_config,
                )

                environment.setenv(
                    "COGNIVERSE_CONFIG",
                    materialise_test_pipeline_config(manager.http_port),
                )

                yield manager
        finally:
            manager.cleanup()

    @pytest.fixture(autouse=True)
    def configured_inference_services(self, vespa_backend, inference_endpoints):
        _persist_inference_services(vespa_backend.http_port, inference_endpoints)

    @pytest.fixture
    def vespa_test_videos(self, vespa_backend):
        """Use the exact tracked videos copied into the isolated test directory."""
        videos = sorted(Path(vespa_backend.test_videos_dir).glob("*.mp4"))
        assert tuple(video.name for video in videos) == (
            "v_-6dz6tBH77I.mp4",
            "v_-D1gdv_gQyw.mp4",
        )
        return videos

    @pytest.mark.slow
    @pytest.mark.requires_inference("vllm_omni_embed")
    @pytest.mark.asyncio
    async def test_lightweight_vespa_ingestion(
        self, vespa_backend, vespa_test_videos, tmp_path
    ):
        """Test lightweight ingestion to Vespa (no heavy models)."""
        # Test with basic frame extraction only
        from cogniverse_runtime.ingestion.pipeline import (
            PipelineConfig,
            VideoIngestionPipeline,
        )

        config_manager = create_default_config_manager()
        config = PipelineConfig.from_config(
            tenant_id="test:unit", config_manager=config_manager
        )
        config.video_dir = vespa_test_videos[0].parent
        config.search_backend = "vespa"
        config.transcribe_audio = False
        config.generate_descriptions = False
        config.max_frames_per_video = 1

        from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader

        schema_loader = FilesystemSchemaLoader(Path("configs/schemas"))
        pipeline = VideoIngestionPipeline(
            tenant_id="test_tenant",
            config=config,
            config_manager=config_manager,
            schema_loader=schema_loader,
            schema_name="video_embeddinggemma2_sv_chunk_30s",
        )

        # Process just one video
        result = await pipeline.process_video_async(vespa_test_videos[0])

        # Confirm the right video was processed without error, not merely that
        # some dict with a video_id key came back.
        assert result is not None
        assert "error" not in result, f"ingestion errored: {result}"
        assert result["video_id"] == vespa_test_videos[0].stem

    @pytest.mark.colpali
    @pytest.mark.local_only
    @pytest.mark.requires_inference("vllm_colpali")
    @skip_heavy_models_in_ci
    @pytest.mark.asyncio
    async def test_colpali_vespa_ingestion(
        self, vespa_backend, vespa_test_videos, tmp_path
    ):
        """Test ColPali model ingestion to Vespa (local only)."""
        from cogniverse_runtime.ingestion.pipeline import (
            PipelineConfig,
            VideoIngestionPipeline,
        )

        config_manager = create_default_config_manager()
        config = PipelineConfig.from_config(
            tenant_id="test:unit", config_manager=config_manager
        )
        config.video_dir = vespa_test_videos[0].parent
        config.search_backend = "vespa"
        config.max_frames_per_video = 2
        config.generate_descriptions = False

        from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader

        schema_loader = FilesystemSchemaLoader(Path("configs/schemas"))
        pipeline = VideoIngestionPipeline(
            tenant_id="test_tenant",
            config=config,
            config_manager=config_manager,
            schema_loader=schema_loader,
            schema_name="video_colpali_smol500_mv_frame",
        )
        result = await pipeline.process_video_async(vespa_test_videos[0])

        assert result is not None
        assert "embeddings" in result.get("results", {})

    @pytest.mark.slow
    @pytest.mark.requires_inference("vllm_omni_embed")
    @pytest.mark.requires_inference("vllm_asr")
    @pytest.mark.asyncio
    async def test_omni_video_search_finds_each_video_and_its_chunks(
        self, vespa_backend, vespa_test_videos
    ):
        """Both tracked videos through the EmbeddingGemma 2 chunk profile: the
        pipeline feeds one document per chunk the segmenter cuts, and the
        search agent, given words from each video's human caption, ranks that
        video first."""
        import logging

        from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
        from cogniverse_runtime.ingestion.pipeline import (
            PipelineConfig,
            VideoIngestionPipeline,
        )
        from cogniverse_runtime.ingestion.processors.single_vector_processor import (
            SingleVectorVideoProcessor,
        )

        profile_name = "video_embeddinggemma2_sv_chunk_6s"
        config_manager = create_default_config_manager()
        config = PipelineConfig.from_config(
            tenant_id="test:unit", config_manager=config_manager
        )
        config.video_dir = vespa_test_videos[0].parent
        config.search_backend = "vespa"
        pipeline = VideoIngestionPipeline(
            tenant_id="test_tenant",
            config=config,
            config_manager=config_manager,
            schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
            schema_name=profile_name,
        )
        fed = {}
        for video in vespa_test_videos:
            result = await pipeline.process_video_async(video)
            assert "error" not in result, result
            fed[video.stem] = result["results"]["embeddings"]["documents_fed"]
        profile = json.loads(Path("configs/config.json").read_text())["backend"][
            "profiles"
        ][profile_name]
        segmenter = SingleVectorVideoProcessor(
            logging.getLogger("test"),
            **profile["strategies"]["segmentation"]["params"],
        )
        agent = _search_agent(profile_name, vespa_backend)

        found = {
            stem: agent.search_by_text(
                query, tenant_id="test_tenant", modality="video", top_k=100
            )
            for stem, query in CAPTION_QUERIES.items()
        }

        assert {stem: _video_order(hits) for stem, hits in found.items()} == {
            "v_-6dz6tBH77I": ["v_-6dz6tBH77I", "v_-D1gdv_gQyw"],
            "v_-D1gdv_gQyw": ["v_-D1gdv_gQyw", "v_-6dz6tBH77I"],
        }
        assert fed == {
            video.stem: len(
                segmenter._calculate_segment_boundaries(
                    segmenter._get_video_info(video)["duration"]
                )
            )
            for video in vespa_test_videos
        }

    @pytest.mark.slow
    @pytest.mark.requires_inference("vllm_omni_embed")
    @pytest.mark.requires_inference("vllm_asr")
    @pytest.mark.asyncio
    async def test_omni_audio_search_finds_each_clip_by_its_sound(
        self, vespa_backend, vespa_test_videos, tmp_path
    ):
        """Both tracked clips through the EmbeddingGemma 2 audio profile land
        as one document per window of at most 10 s, and the audio agent's
        search by sound, given four seconds of either clip, ranks that clip
        first."""

        crops = await _ingest_two_audio_clips(
            "audio_embeddinggemma2", vespa_backend, vespa_test_videos, tmp_path
        )
        agent = _audio_agent("audio_embeddinggemma2", "vllm_omni_embed", vespa_backend)

        found = {
            stem: await agent.find_similar_audio(
                str(crop), similarity_type="acoustic", limit=10
            )
            for stem, crop in crops.items()
        }

        assert {stem: _clip_order(r) for stem, r in found.items()} == {
            "v_-6dz6tBH77I": ["v_-6dz6tBH77I", "v_-D1gdv_gQyw"],
            "v_-D1gdv_gQyw": ["v_-D1gdv_gQyw", "v_-6dz6tBH77I"],
        }
        assert [
            sorted(Counter(r.audio_id for r in results).items())
            for results in found.values()
        ] == [[("v_-6dz6tBH77I", 1), ("v_-D1gdv_gQyw", 2)]] * 2

    @pytest.mark.slow
    @pytest.mark.requires_inference("clap_embed")
    @pytest.mark.requires_inference("vllm_omni_embed")
    @pytest.mark.requires_inference("vllm_asr")
    @pytest.mark.asyncio
    async def test_audio_search_finds_a_clip_by_its_sound_with_or_without_speech(
        self, vespa_backend, vespa_test_videos, tmp_path
    ):
        """Two clips through the CLAP profile: v_-6dz6tBH77I, in which Whisper
        finds no speech, and v_-D1gdv_gQyw, which has speech. The audio agent's
        search by sound, given four seconds of either clip, ranks that clip
        first; its default search, given words of the spoken clip, ranks the
        spoken clip first; the clip without speech carries no transcript."""
        crops = await _ingest_two_audio_clips(
            "audio_clap_embeddinggemma2", vespa_backend, vespa_test_videos, tmp_path
        )
        agent = _audio_agent("audio_clap_embeddinggemma2", "clap_embed", vespa_backend)

        by_sound = {
            stem: await agent.find_similar_audio(
                str(crop), similarity_type="acoustic", limit=10
            )
            for stem, crop in crops.items()
        }
        transcripts = {
            (r.audio_id, r.transcript) for results in by_sound.values() for r in results
        }
        silent = {t for clip, t in transcripts if clip == "v_-6dz6tBH77I"}
        [spoken] = [t for clip, t in transcripts if clip == "v_-D1gdv_gQyw"][:1]
        by_words = await agent.search_audio(" ".join(spoken.split()[:8]), limit=10)

        assert silent == {""}
        assert len(spoken.split()) >= 8, spoken
        assert {stem: _clip_order(r) for stem, r in by_sound.items()} == {
            "v_-6dz6tBH77I": ["v_-6dz6tBH77I", "v_-D1gdv_gQyw"],
            "v_-D1gdv_gQyw": ["v_-D1gdv_gQyw", "v_-6dz6tBH77I"],
        }
        assert _clip_order(by_words) == ["v_-D1gdv_gQyw", "v_-6dz6tBH77I"]

    @pytest.mark.local_only
    @pytest.mark.requires_inference("vllm_omni_embed")
    @pytest.mark.requires_inference("vllm_asr")
    @skip_heavy_models_in_ci
    @skip_if_low_memory
    @pytest.mark.asyncio
    async def test_concurrent_ingestion_keeps_per_video_source_url(
        self, vespa_backend, vespa_test_videos, tmp_path
    ):
        """Two videos ingested CONCURRENTLY through ONE pipeline must land in
        Vespa each carrying its OWN source_url — never cross-assigned.

        Real EmbeddingGemma 2 embeddings, real Vespa feed, real concurrency. The
        pipeline shares one instance across the concurrent videos; when the
        per-video identity lived on that shared instance a downstream await let
        one video overwrite another's video_path/source_url, so a video's
        documents were fed under the sibling's source_url. This drives the real
        concurrent path and reads the persisted documents back out of Vespa.
        """

        from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
        from cogniverse_runtime.ingestion.pipeline import (
            PipelineConfig,
            VideoIngestionPipeline,
        )

        assert len(vespa_test_videos) >= 2, "need two distinct test videos"
        v0, v1 = vespa_test_videos[0], vespa_test_videos[1]

        config_manager = create_default_config_manager()
        config = PipelineConfig.from_config(
            tenant_id="test:unit", config_manager=config_manager
        )
        config.video_dir = v0.parent
        config.search_backend = "vespa"
        config.max_frames_per_video = 1

        schema_loader = FilesystemSchemaLoader(Path("configs/schemas"))
        pipeline = VideoIngestionPipeline(
            tenant_id="test_tenant",
            config=config,
            config_manager=config_manager,
            schema_loader=schema_loader,
            schema_name="video_embeddinggemma2_sv_chunk_6s",
        )

        await pipeline.process_videos_concurrent([v0, v1], max_concurrent=2)

        agent = _search_agent("video_embeddinggemma2_sv_chunk_6s", vespa_backend)
        children = [
            {"fields": hit}
            for query in CAPTION_QUERIES.values()
            for hit in agent.search_by_text(
                query, tenant_id="test_tenant", modality="video", top_k=100
            )
        ]

        stems = {v0.stem, v1.stem}
        by_video: dict[str, set] = {}
        for child in children:
            fields = child.get("fields") or {}
            vid = fields.get("video_id")
            if vid in stems:
                by_video.setdefault(vid, set()).add(fields.get("source_url"))

        # Both videos fed documents.
        assert set(by_video) == stems, f"missing a video in Vespa: {by_video}"

        # Each video's documents carry exactly ONE source_url, and it is that
        # video's own — not the sibling's. Cross-assignment (the bug) shows up
        # here as a video_id mapped to the wrong or to multiple source_urls.
        assert len(by_video[v0.stem]) == 1, by_video
        assert len(by_video[v1.stem]) == 1, by_video
        src0 = next(iter(by_video[v0.stem]))
        src1 = next(iter(by_video[v1.stem]))
        assert src0 != src1, f"both videos share a source_url: {src0!r}"
        assert src0.endswith(v0.name), f"{v0.stem} carries wrong source_url {src0!r}"
        assert src1.endswith(v1.name), f"{v1.stem} carries wrong source_url {src1!r}"

    @pytest.mark.colpali
    @pytest.mark.local_only
    @pytest.mark.requires_inference("vllm_colpali")
    @skip_heavy_models_in_ci
    @pytest.mark.asyncio
    async def test_colqwen_vespa_ingestion(
        self, vespa_backend, vespa_test_videos, tmp_path
    ):
        """Test ColQwen model ingestion to Vespa (local only)."""
        from cogniverse_runtime.ingestion.pipeline import (
            PipelineConfig,
            VideoIngestionPipeline,
        )

        config_manager = create_default_config_manager()
        config = PipelineConfig.from_config(
            tenant_id="test:unit", config_manager=config_manager
        )
        config.video_dir = vespa_test_videos[0].parent
        config.search_backend = "vespa"
        config.max_frames_per_video = 1

        from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader

        schema_loader = FilesystemSchemaLoader(Path("configs/schemas"))
        pipeline = VideoIngestionPipeline(
            tenant_id="test_tenant",
            config=config,
            config_manager=config_manager,
            schema_loader=schema_loader,
            schema_name="video_colqwen_omni_mv_chunk_30s",
        )
        result = await pipeline.process_video_async(vespa_test_videos[0])

        assert result is not None
        assert "embeddings" in result.get("results", {})


@pytest.mark.integration
@pytest.mark.requires_docker
class TestVespaIngestionViaMinio:
    """Pipeline-level ingestion test that reads from MinIO instead of a local
    directory. Verifies that the unified-MediaLocator wiring works through
    ``VideoIngestionPipeline.process_video_async`` end-to-end against real
    Vespa + real MinIO containers.

    Heavy model invocation (ColPali / EmbeddingGemma 2 / ColQwen) is disabled so
    the test is runnable without GPU/large model weights — the focus is the
    URI → locator → orchestrator → Vespa chain, not the
    embedding model itself.
    """

    @pytest.mark.asyncio
    async def test_pipeline_ingests_from_minio_uri(
        self,
        ingestion_vespa_backend,
        populated_minio_corpus,
        minio_instance,
        tmp_path,
    ):
        from cogniverse_runtime.ingestion.pipeline import (
            PipelineConfig,
            VideoIngestionPipeline,
        )

        app_config = {
            "media": {
                "default_uri_scheme": "s3",
                "uri_prefix": f"{populated_minio_corpus['media_root_uri']}/",
                "cache": {
                    "base_dir": str(tmp_path / "media-cache"),
                    "max_bytes_gb": 1,
                },
                "backends": {
                    "s3": {
                        "endpoint_url": minio_instance.endpoint,
                        "region": "us-east-1",
                        "anon": False,
                    },
                },
            },
            "pipeline_cache": {"enabled": False},
            "backend": {
                "profiles": {
                    "video_embeddinggemma2_sv_chunk_30s": {
                        "strategies": {
                            "segmentation": {
                                "class": "FrameSegmentationStrategy",
                                "params": {"fps": 1.0},
                            },
                            "transcription": {
                                "class": "AudioTranscriptionStrategy",
                                "params": {},
                            },
                            "description": {
                                "class": "NoDescriptionStrategy",
                                "params": {},
                            },
                            "embedding": {
                                "class": "MultiVectorEmbeddingStrategy",
                                "params": {},
                            },
                        }
                    }
                }
            },
        }

        config = PipelineConfig(
            extract_keyframes=False,
            transcribe_audio=False,
            generate_descriptions=False,
            generate_embeddings=False,
            search_backend="vespa",
            media_root_uri=populated_minio_corpus["media_root_uri"],
            output_dir=tmp_path / "output",
        )

        pipeline = VideoIngestionPipeline(
            tenant_id="test:minio",
            config=config,
            app_config=app_config,
        )

        # Real locator.list against MinIO returns canonical s3:// URIs.
        files = pipeline.get_video_files()
        assert files, "pipeline.get_video_files() returned nothing from MinIO"
        assert all(isinstance(f, str) and f.startswith("s3://") for f in files)

        # Real locator.localize fetches the bytes from MinIO into the cache;
        # the orchestrator stamps source_url onto the results dict.
        first_uri = files[0]
        results = await pipeline.process_video_async(first_uri)

        assert results is not None
        assert results["source_url"] == first_uri, (
            f"orchestrator should stamp source_url with the canonical s3:// URI; "
            f"got {results.get('source_url')!r}"
        )
        # The localized path must exist on disk (locator fetched from MinIO).
        local_path = Path(results["video_path"])
        assert local_path.exists()
        assert pipeline.locator.cache.base_dir in local_path.parents


@pytest.mark.integration
@pytest.mark.local_only
@skip_if_ci
@pytest.mark.requires_inference("clap_embed")
class TestComprehensiveIngestion:
    """Comprehensive ingestion tests (local development only)."""

    @pytest.fixture(autouse=True)
    def configured_inference_services(
        self, ingestion_vespa_backend, inference_endpoints
    ):
        _persist_inference_services(
            ingestion_vespa_backend["http_port"], inference_endpoints
        )

    @pytest.fixture
    def all_test_videos(self):
        """Get all committed test videos (present on every checkout)."""
        test_dir = Path("tests/system/resources/videos")
        videos = list(test_dir.glob("*.mp4"))
        if not videos:
            pytest.fail(f"Test videos not available at {test_dir}")
        return videos

    @pytest.mark.slow
    @pytest.mark.requires_vespa
    @pytest.mark.requires_inference("vllm_asr")
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "profiles_to_test",
        [
            pytest.param(
                [
                    "video_embeddinggemma2_sv_chunk_30s",
                    "video_embeddinggemma2_sv_chunk_6s",
                ],
                marks=pytest.mark.requires_inference("vllm_omni_embed"),
                id="embeddinggemma2",
            ),
            pytest.param(
                ["video_colpali_smol500_mv_frame", "video_colqwen_omni_mv_chunk_30s"],
                marks=[
                    pytest.mark.colpali,
                    pytest.mark.requires_inference("vllm_colpali"),
                ],
                id="colpali",
            ),
        ],
    )
    async def test_multi_profile_ingestion(
        self, ingestion_vespa_backend, all_test_videos, tmp_path, profiles_to_test
    ):
        """Test ingestion with multiple profiles.

        Gated on the embedding service the profiles name: the pipeline raises
        at initialization when its URL is absent.
        """

        from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
        from cogniverse_runtime.ingestion.pipeline import (
            PipelineConfig,
            VideoIngestionPipeline,
        )

        results = {}
        for profile in profiles_to_test:
            config_manager = create_default_config_manager()
            config = PipelineConfig.from_config(
                tenant_id="test:unit", config_manager=config_manager
            )
            config.video_dir = all_test_videos[0].parent
            config.search_backend = "vespa"
            config.max_frames_per_video = 1
            config.generate_descriptions = False

            schema_loader = FilesystemSchemaLoader(Path("configs/schemas"))
            pipeline = VideoIngestionPipeline(
                tenant_id="test_tenant",
                config=config,
                config_manager=config_manager,
                schema_loader=schema_loader,
                schema_name=profile,
            )
            # No try/except: a per-profile failure must surface, not be
            # swallowed and masked by "at least one succeeded".
            results[profile] = await pipeline.process_video_async(all_test_videos[0])

        # Every gated profile must ingest successfully.
        assert set(results) == set(profiles_to_test)
        for profile, result in results.items():
            assert result is not None and "video_id" in result, (
                f"Profile {profile} did not ingest: {result}"
            )

    @pytest.mark.benchmark
    @pytest.mark.requires_vespa
    @pytest.mark.requires_inference("vllm_omni_embed")
    @pytest.mark.requires_inference("vllm_asr")
    @pytest.mark.asyncio
    async def test_ingestion_performance(
        self, ingestion_vespa_backend, all_test_videos, tmp_path
    ):
        """Benchmark ingestion performance."""

        from cogniverse_runtime.ingestion.pipeline import (
            PipelineConfig,
            VideoIngestionPipeline,
        )

        config_manager = create_default_config_manager()
        config = PipelineConfig.from_config(
            tenant_id="test:unit", config_manager=config_manager
        )
        config.video_dir = all_test_videos[0].parent
        config.search_backend = "vespa"
        config.max_frames_per_video = 5
        config.generate_descriptions = False

        from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader

        schema_loader = FilesystemSchemaLoader(Path("configs/schemas"))
        pipeline = VideoIngestionPipeline(
            tenant_id="test_tenant",
            config=config,
            config_manager=config_manager,
            schema_loader=schema_loader,
            schema_name="video_embeddinggemma2_sv_chunk_30s",
        )

        start_time = time.time()
        result = await pipeline.process_video_async(all_test_videos[0])
        end_time = time.time()

        processing_time = end_time - start_time
        print(f"Processing time: {processing_time:.2f} seconds")

        assert result is not None
        assert processing_time < 7200


@pytest.mark.integration
class TestProfileConfigPropagation:
    """Test that profile config keys survive the full config system roundtrip.

    Regression test for model_loader being lost when tenant profiles
    (stored via POST /admin/profiles) replace system profiles (from config.json)
    during ConfigUtils._ensure_backend_config() merge.
    """

    def test_model_loader_survives_config_roundtrip(self, ingestion_vespa_backend):
        """model_loader from config.json must reach EmbeddingGeneratorImpl.

        The full path: config.json → ConfigUtils.get("backend") → profiles →
        create_embedding_generator → EmbeddingGeneratorImpl.profile_config.
        If model_loader is missing, embeddings silently fail to generate.
        """
        config_manager = create_default_config_manager()
        from cogniverse_foundation.config.utils import get_config

        config = get_config(tenant_id="test:unit", config_manager=config_manager)
        backend = config.get("backend")
        profiles = backend.get("profiles", {})

        # Check every profile that has model_loader in config.json
        import json

        config_path = Path("configs/config.json")
        if not config_path.exists():
            pytest.skip("configs/config.json not found")

        raw_config = json.loads(config_path.read_text())
        raw_profiles = raw_config.get("backend", {}).get("profiles", {})

        for profile_name, raw_profile in raw_profiles.items():
            raw_loader = raw_profile.get("model_loader")
            if not raw_loader:
                continue

            merged_profile = profiles.get(profile_name, {})
            merged_loader = merged_profile.get("model_loader")

            assert merged_loader == raw_loader, (
                f"Profile '{profile_name}': model_loader={merged_loader!r} "
                f"after config merge, expected {raw_loader!r}. "
                f"Tenant profile override likely erased the system value."
            )

    def test_tenant_deployed_profile_preserves_system_model_loader(
        self, ingestion_vespa_backend
    ):
        """Deploying a tenant profile must not erase system model_loader.

        Simulates: POST /admin/profiles → stores tenant BackendConfig → merge
        with system config → model_loader must still be present.
        """
        config_manager = create_default_config_manager()
        from cogniverse_foundation.config.unified_config import (
            BackendConfig,
            BackendProfileConfig,
        )

        # Store a tenant profile WITHOUT model_loader (mimics admin API)
        tenant_profile = BackendProfileConfig(
            profile_name="video_embeddinggemma2_sv_chunk_30s",
            type="video",
            embedding_model="google/embeddinggemma-2",
            embedding_type="single_vector",
            schema_name="video_embeddinggemma2_sv_chunk_30s",
            strategies={"float_binary": {}},
        )
        assert tenant_profile.model_loader == ""  # Empty by default

        tenant_backend = BackendConfig(
            tenant_id="merge_test_tenant",
            profiles={"video_embeddinggemma2_sv_chunk_30s": tenant_profile},
        )
        config_manager.set_backend_config(tenant_backend, tenant_id="merge_test_tenant")

        # Now get config through ConfigUtils — should merge with system
        from cogniverse_foundation.config.utils import get_config

        config = get_config(
            tenant_id="merge_test_tenant", config_manager=config_manager
        )
        backend = config.get("backend")
        merged = backend.get("profiles", {}).get(
            "video_embeddinggemma2_sv_chunk_30s", {}
        )

        assert merged.get("model_loader") == "embeddinggemma2", (
            f"model_loader lost after tenant merge: got {merged.get('model_loader')!r}. "
            f"ConfigUtils._ensure_backend_config must merge, not replace profiles."
        )


async def _ingest_two_audio_clips(profile_name, vespa_backend, videos, tmp_path):
    """The two tracked clips' sound uploaded to ``profile_name`` through the
    production pipeline; a four-second crop of each to search with."""
    import subprocess

    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
    from cogniverse_runtime.ingestion.pipeline import (
        PipelineConfig,
        VideoIngestionPipeline,
    )

    audio_dir = tmp_path / "audio"
    crop_dir = tmp_path / "crops"
    audio_dir.mkdir()
    crop_dir.mkdir()
    crops = {}
    for video in videos:
        wav = audio_dir / f"{video.stem}.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(video),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "48000",
                str(wav),
            ],
            check=True,
        )
        crops[video.stem] = crop_dir / f"{video.stem}.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(wav),
                "-t",
                "4",
                str(crops[video.stem]),
            ],
            check=True,
        )
    config_manager = create_default_config_manager()
    config = PipelineConfig.from_config(
        tenant_id="test:unit", config_manager=config_manager
    )
    config.video_dir = audio_dir
    config.search_backend = "vespa"
    pipeline = VideoIngestionPipeline(
        tenant_id="test_tenant",
        config=config,
        config_manager=config_manager,
        schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
        schema_name=profile_name,
    )
    for wav in sorted(audio_dir.glob("*.wav")):
        result = await pipeline.process_video_async(wav)
        assert "error" not in result, result
    return crops


def _audio_agent(profile, acoustic_service, vespa_backend):
    """The audio agent production builds for ``profile``, on the test Vespa."""
    from cogniverse_agents.audio_analysis_agent import (
        AudioAnalysisAgent,
        AudioAnalysisDeps,
    )
    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
    from cogniverse_foundation.config.utils import get_config

    config_manager = create_default_config_manager()
    schema = json.loads(Path("configs/config.json").read_text())["backend"]["profiles"][
        profile
    ]["schema_name"]
    return AudioAnalysisAgent(
        deps=AudioAnalysisDeps(
            tenant_id="test_tenant",
            vespa_endpoint=f"http://localhost:{vespa_backend.http_port}",
            audio_profile=profile,
            audio_schema=schema,
            acoustic_service=acoustic_service,
            acoustic_endpoint=json.loads(os.environ["INFERENCE_SERVICE_URLS"])[
                acoustic_service
            ],
            deployed_audio_schema=True,
            config_manager=config_manager,
            schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
            backend_config={
                "url": "http://localhost",
                "port": vespa_backend.http_port,
                "config_port": vespa_backend.config_port,
                "schema_name": schema,
                "backend": get_config("test_tenant", config_manager).get("backend"),
            },
        )
    )


def _clip_order(results) -> list:
    """The clips of ``results`` in the order each first appears."""
    order = []
    for result in results:
        if result.audio_id not in order:
            order.append(result.audio_id)
    return order


# Words from each tracked video's human caption
# (data/testset/Test_Human_Annotated_Captions).
CAPTION_QUERIES = {
    "v_-6dz6tBH77I": "a man in athletic clothes spinning in a net and throwing a disk",
    "v_-D1gdv_gQyw": "a man in a yellow t-shirt starting a fire with a knife in the woods",
}


def _search_agent(profile, vespa_backend):
    """The search agent production builds for ``profile``, on the test Vespa."""
    from cogniverse_agents.search_agent import SearchAgent, SearchAgentDeps
    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader

    return SearchAgent(
        deps=SearchAgentDeps(
            profile=profile,
            tenant_id="test_tenant",
            backend_url="http://localhost",
            backend_port=vespa_backend.http_port,
            backend_config_port=vespa_backend.config_port,
            auto_create_memory_schema=False,
        ),
        schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
        config_manager=create_default_config_manager(),
    )


def _video_order(hits) -> list:
    """The videos of ``hits`` in the order each first appears."""
    order = []
    for hit in hits:
        if hit["video_id"] not in order:
            order.append(hit["video_id"])
    return order
