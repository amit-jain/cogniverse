"""
Comprehensive unit tests for EmbeddingGeneratorImpl to improve coverage.

Tests the unified embedding generation logic with proper mocking.
"""

import base64
import json
import subprocess
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest
import requests

from cogniverse_core.ingestion.exceptions import EmbeddingGenerationError
from cogniverse_runtime.ingestion.processors.embedding_generator.embedding_generator import (
    EmbeddingResult,
)
from cogniverse_runtime.ingestion.processors.embedding_generator.embedding_generator_impl import (
    EmbeddingGeneratorImpl,
)
from tests.fixtures.colpali_opt_in import COLPALI_PROFILES, COLPALI_SCHEMAS

_SAMPLE_VIDEO = (
    Path(__file__).resolve().parents[2] / "system/resources/videos/v_-6dz6tBH77I.mp4"
)
_EMPTY_EMBEDDING_CONTEXT = (
    " (Context: model_name=None, segment_count=None, embedding_type=None)"
)


@contextmanager
def _chunk_embedding_server(response_handler):
    requests_seen: list[dict[str, object]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_length)
            body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            requests_seen.append(body)
            status_code, payload = response_handler(body)
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode("utf-8"))

        def log_message(self, format, *args):  # pragma: no cover - quiet test server
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", requests_seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _make_two_second_chunk(tmp_path: Path) -> Path:
    chunk_path = tmp_path / "chunk.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(_SAMPLE_VIDEO),
            "-t",
            "2",
            "-c",
            "copy",
            str(chunk_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return chunk_path


def _sampled_frame_count(
    chunk_path: Path, target_fps: float = 0.5
) -> tuple[int, int, int]:
    cap = cv2.VideoCapture(str(chunk_path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        interval = int(fps / target_fps) if fps > target_fps else 1
        sampled_indices = list(range(0, frame_count, interval))[:10]
        return frame_count, interval, len(sampled_indices)
    finally:
        cap.release()


@pytest.mark.unit
@pytest.mark.ci_safe
class TestEmbeddingGeneratorImpl:
    """Tests for EmbeddingGeneratorImpl."""

    @pytest.fixture
    def mock_logger(self):
        return Mock()

    @pytest.fixture
    def mock_backend_client(self):
        client = Mock()
        client.feed_document.return_value = True
        return client

    @pytest.fixture
    def basic_config(self):
        return {
            "schema_name": "test_schema",
            "embedding_model": "test_model",
            "storage_mode": "multi_doc",
            "embedding_type": "multi_vector",
            "model_loader": "embeddinggemma2",
        }

    @pytest.fixture
    def frame_based_config(self):
        return {
            "schema_name": "test_schema",
            "embedding_model": "test_model",
            "storage_mode": "multi_doc",
            "embedding_type": "multi_vector",
            "model_loader": "colpali",
        }

    @patch("cogniverse_core.common.models.get_or_load_model")
    def test_initialization_with_model_load(
        self, mock_get_model, basic_config, mock_logger, mock_backend_client
    ):
        """Test EmbeddingGeneratorImpl initialization loads model for embeddinggemma2."""
        mock_loader = Mock()
        mock_get_model.return_value = (mock_loader, None)

        generator = EmbeddingGeneratorImpl(
            basic_config, mock_logger, mock_backend_client
        )

        assert generator.profile_config == basic_config
        assert generator.model_name == "test_model"
        assert generator.backend_client == mock_backend_client
        assert generator.schema_name == "test_schema"
        assert generator.storage_mode == "multi_doc"
        assert generator.segment_loader == mock_loader

        mock_get_model.assert_called_once_with("test_model", basic_config, mock_logger)

    @patch("cogniverse_core.common.models.get_or_load_model")
    def test_initialization_frame_based_no_model_load(
        self, mock_get_model, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test EmbeddingGeneratorImpl initialization without model loading for frame-based."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )

        assert generator.model is None
        assert generator.processor is None
        assert generator.segment_loader is None

        # Model should not be loaded for frame_based
        mock_get_model.assert_not_called()

    @patch("cogniverse_core.common.models.get_or_load_model")
    def test_initialization_embeddinggemma2_model(
        self, mock_get_model, mock_logger, mock_backend_client
    ):
        """Test EmbeddingGeneratorImpl initialization with EmbeddingGemma 2."""
        config = {
            "schema_name": "test_schema",
            "embedding_model": "google/embeddinggemma-2",
            "embedding_type": "single_vector",
            "model_loader": "embeddinggemma2",
        }

        mock_loader = Mock()
        mock_get_model.return_value = (mock_loader, None)

        generator = EmbeddingGeneratorImpl(config, mock_logger, mock_backend_client)

        assert generator.segment_loader == mock_loader
        assert generator.model is None

    def test_initialization_embeddinggemma2_loads_the_remote_segment_embedder(
        self, mock_logger, mock_backend_client
    ):
        """An EmbeddingGemma 2 profile embeds each segment remotely, sending
        the media its ``modalities`` name."""
        config = {
            "schema_name": "video_embeddinggemma2_sv_chunk_6s",
            "embedding_model": "google/embeddinggemma-2",
            "embedding_type": "single_vector",
            "model_loader": "embeddinggemma2",
            "modalities": ["video", "audio"],
            "remote_inference_url": "http://127.0.0.1:9",
        }

        generator = EmbeddingGeneratorImpl(config, mock_logger, mock_backend_client)

        assert type(generator.segment_loader).__name__ == "_EmbeddingGemma2Remote"
        assert generator.segment_loader.modalities == ("video", "audio")
        assert generator.segment_loader.client.endpoint_url == "http://127.0.0.1:9"
        assert generator.model is None

    @patch("cogniverse_core.common.models.get_or_load_model")
    def test_load_model_error_handling(
        self, mock_get_model, basic_config, mock_logger, mock_backend_client
    ):
        """Test _load_model error handling."""
        mock_get_model.side_effect = Exception("Model loading failed")

        with pytest.raises(Exception, match="Model loading failed"):
            EmbeddingGeneratorImpl(basic_config, mock_logger, mock_backend_client)

        mock_logger.error.assert_called_with(
            "Failed to load model: Model loading failed"
        )

    def test_should_load_model_logic(self, mock_logger, mock_backend_client):
        """Test _should_load_model dispatches on model_loader."""
        # ColPali/ColQwen should NOT load model at init (deferred to first use)
        for loader in ("colpali", "colqwen"):
            config = {
                "embedding_type": "multi_vector",
                "embedding_model": "test_model",
                "model_loader": loader,
            }
            with patch(
                "cogniverse_core.common.models.get_or_load_model",
                return_value=(Mock(), Mock()),
            ):
                generator = EmbeddingGeneratorImpl(
                    config, mock_logger, mock_backend_client
                )
                assert generator._should_load_model() is False, (
                    f"model_loader={loader} should defer model loading"
                )

        # ColBERT and EmbeddingGemma 2 should load model at init
        for loader in ("colbert", "embeddinggemma2"):
            config = {
                "embedding_type": "multi_vector",
                "embedding_model": "test_model",
                "model_loader": loader,
            }
            with patch(
                "cogniverse_core.common.models.get_or_load_model",
                return_value=(Mock(), Mock()),
            ):
                generator = EmbeddingGeneratorImpl(
                    config, mock_logger, mock_backend_client
                )
                assert generator._should_load_model() is True, (
                    f"model_loader={loader} should load model at init"
                )

    def test_extract_segments_basic(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test _extract_segments with basic segments key."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )

        video_data = {
            "segments": [
                {"start_time": 0.0, "end_time": 10.0},
                {"start_time": 10.0, "end_time": 20.0},
            ]
        }

        segments = generator._extract_segments(video_data)

        assert len(segments) == 2
        assert segments[0]["start_time"] == 0.0
        assert segments[1]["end_time"] == 20.0

    def test_extract_segments_keyframes(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test _extract_segments with keyframes key."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )

        video_data = {
            "keyframes": [
                {"timestamp": 0.0, "frame_data": "frame1"},
                {"timestamp": 5.0, "frame_data": "frame2"},
            ]
        }

        segments = generator._extract_segments(video_data)

        assert len(segments) == 2
        assert segments[0]["timestamp"] == 0.0
        assert segments[1]["frame_data"] == "frame2"

    def test_extract_segments_nested_structure(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test _extract_segments with nested dict structure."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )

        video_data = {
            "frames": {
                "keyframes": [
                    {"timestamp": 0.0, "frame_data": "frame1"},
                    {"timestamp": 5.0, "frame_data": "frame2"},
                ]
            }
        }

        segments = generator._extract_segments(video_data)

        assert len(segments) == 2
        assert segments[0]["timestamp"] == 0.0

    def test_extract_segments_single_vector_processing(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test _extract_segments with single_vector_processing structure."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )

        video_data = {
            "single_vector_processing": {
                "segments": [
                    {"start_time": 0.0, "end_time": 30.0},
                    {"start_time": 30.0, "end_time": 60.0},
                ]
            }
        }

        segments = generator._extract_segments(video_data)

        assert len(segments) == 2
        assert segments[0]["start_time"] == 0.0
        assert segments[1]["end_time"] == 60.0

    def test_extract_segments_no_segments_found(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test _extract_segments when no segments found."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )

        video_data = {"video_id": "test", "other_data": "value"}

        segments = generator._extract_segments(video_data)

        assert segments == []

    def test_generate_embeddings_no_segments(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test generate_embeddings when no segments found."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )

        video_data = {"video_id": "test_video"}

        result = generator.generate_embeddings(video_data, Path("/tmp"))

        assert result.video_id == "test_video"
        assert result.total_documents == 0
        assert result.documents_processed == 0
        assert result.documents_fed == 0
        assert result.errors == [
            {
                "segment_id": "test_video",
                "error_type": "NoSegments",
                "error": "No segments found in video_data",
            }
        ]
        assert result.processing_time >= 0

    def test_generate_embeddings_multi_doc_mode(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test generate_embeddings in multi-document mode."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )

        video_data = {
            "video_id": "test_video",
            "segments": [
                {"start_time": 0.0, "end_time": 10.0},
                {"start_time": 10.0, "end_time": 20.0},
            ],
            "storage_mode": "multi_doc",
        }

        expected_result = EmbeddingResult(
            video_id="test_video",
            total_documents=2,
            documents_processed=2,
            documents_fed=2,
            processing_time=0,
            errors=[],
            metadata={"num_segments": 2},
        )

        with patch.object(
            generator, "_process_multi_documents", return_value=expected_result
        ) as mock_multi:
            result = generator.generate_embeddings(video_data, Path("/tmp"))

            mock_multi.assert_called_once()
            assert result.video_id == "test_video"
            assert result.total_documents == 2
            assert result.processing_time > 0  # Should be set by generate_embeddings

    def test_generate_embeddings_single_doc_mode(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test generate_embeddings in single-document mode."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )

        video_data = {
            "video_id": "test_video",
            "segments": [
                {"start_time": 0.0, "end_time": 10.0},
                {"start_time": 10.0, "end_time": 20.0},
            ],
            "storage_mode": "single_doc",
        }

        expected_result = EmbeddingResult(
            video_id="test_video",
            total_documents=1,
            documents_processed=1,
            documents_fed=1,
            processing_time=0,
            errors=[],
            metadata={"num_segments": 2},
        )

        with patch.object(
            generator, "_process_single_document", return_value=expected_result
        ) as mock_single:
            result = generator.generate_embeddings(video_data, Path("/tmp"))

            mock_single.assert_called_once()
            assert result.video_id == "test_video"
            assert result.total_documents == 1

    def test_process_multi_documents_success(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test _process_multi_documents successful processing."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )

        video_data = {
            "video_id": "test_video",
            "video_path": "/path/to/video.mp4",
            "transcript": {"full_text": "Test transcript"},
            "descriptions": {"0": "First segment", "1": "Second segment"},
        }

        segments = [
            {"start_time": 0.0, "end_time": 10.0},
            {"start_time": 10.0, "end_time": 20.0},
        ]

        # Mock dependencies
        mock_embeddings = np.random.rand(128)
        mock_doc = {"id": "test_doc"}

        with (
            patch.object(
                generator, "_extract_transcript_text", return_value="Test transcript"
            ),
            patch.object(
                generator, "_generate_segment_embeddings", return_value=mock_embeddings
            ),
            patch.object(generator, "_create_segment_document", return_value=mock_doc),
            patch.object(
                generator,
                "_feed_documents",
                side_effect=lambda docs, errors=None: len(docs),
            ),
        ):
            result = generator._process_multi_documents(video_data, segments)

            assert result.video_id == "test_video"
            assert result.total_documents == 2
            assert result.documents_processed == 2
            assert result.documents_fed == 2
            assert len(result.errors) == 0

    def test_process_multi_documents_segment_error(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test _process_multi_documents with segment processing error."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )

        video_data = {"video_id": "test_video", "video_path": "/path/to/video.mp4"}

        segments = [
            {"start_time": 0.0, "end_time": 10.0},
            {"start_time": 10.0, "end_time": 20.0},
        ]

        with (
            patch.object(generator, "_extract_transcript_text", return_value=""),
            patch.object(
                generator,
                "_generate_segment_embeddings",
                side_effect=Exception("Embedding error"),
            ),
        ):
            result = generator._process_multi_documents(video_data, segments)

            assert result.video_id == "test_video"
            assert result.documents_processed == 0
            assert result.errors[0] == {
                "segment_id": "test_video_seg_0",
                "error_type": "Exception",
                "error": "Embedding error",
            }
            assert result.errors[1] == {
                "segment_id": "test_video_seg_1",
                "error_type": "Exception",
                "error": "Embedding error",
            }

    def test_process_multi_documents_no_embeddings(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test _process_multi_documents when no embeddings generated."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )

        video_data = {"video_id": "test_video", "video_path": "/path/to/video.mp4"}

        segments = [{"start_time": 0.0, "end_time": 10.0}]

        with (
            patch.object(generator, "_extract_transcript_text", return_value=""),
            patch.object(generator, "_generate_segment_embeddings", return_value=None),
        ):
            result = generator._process_multi_documents(video_data, segments)

            assert result.documents_processed == 0
            assert result.documents_fed == 0

    def test_process_single_document_success(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test _process_single_document successful processing."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )

        video_data = {"video_id": "test_video", "video_path": "/path/to/video.mp4"}

        segments = [
            {"start_time": 0.0, "end_time": 10.0},
            {"start_time": 10.0, "end_time": 20.0},
        ]

        # Mock embeddings with different shapes to test stacking
        mock_embeddings1 = np.random.rand(1, 128)
        mock_embeddings2 = np.random.rand(1, 128)
        mock_doc = {"id": "test_doc"}

        with (
            patch.object(
                generator,
                "_generate_segment_embeddings",
                side_effect=[mock_embeddings1, mock_embeddings2],
            ),
            patch.object(generator, "_create_combined_document", return_value=mock_doc),
            patch.object(generator, "_feed_document", return_value=True),
        ):
            result = generator._process_single_document(video_data, segments)

            assert result.video_id == "test_video"
            assert result.total_documents == 1
            assert result.documents_processed == 1
            assert result.documents_fed == 1
            assert len(result.errors) == 0

    def test_process_single_document_no_embeddings(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test _process_single_document when no embeddings generated."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )

        video_data = {"video_id": "test_video", "video_path": "/path/to/video.mp4"}

        segments = [{"start_time": 0.0, "end_time": 10.0}]

        with patch.object(generator, "_generate_segment_embeddings", return_value=None):
            result = generator._process_single_document(video_data, segments)

            assert result.video_id == "test_video"
            assert result.total_documents == 1
            assert result.documents_processed == 0
            assert result.documents_fed == 0
            assert result.errors == [
                {
                    "segment_id": "test_video_seg_0",
                    "error_type": "ValueError",
                    "error": "embedding generation returned no output (see error log)",
                }
            ]

    def test_process_single_document_single_embedding(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test _process_single_document with only one embedding (no stacking)."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )

        video_data = {"video_id": "test_video", "video_path": "/path/to/video.mp4"}

        segments = [{"start_time": 0.0, "end_time": 10.0}]

        mock_embeddings = np.random.rand(1, 128)
        mock_doc = {"id": "test_doc"}

        with (
            patch.object(
                generator, "_generate_segment_embeddings", return_value=mock_embeddings
            ),
            patch.object(
                generator, "_create_combined_document", return_value=mock_doc
            ) as mock_create,
            patch.object(generator, "_feed_document", return_value=True),
        ):
            result = generator._process_single_document(video_data, segments)

            assert result.documents_processed == 1
            # Verify that combined embeddings is the single embedding (no stacking)
            mock_create.assert_called_once()
            call_args = mock_create.call_args[1]
            np.testing.assert_array_equal(call_args["embeddings"], mock_embeddings)

    def test_process_single_document_segment_error(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test _process_single_document with segment processing error."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )

        video_data = {"video_id": "test_video", "video_path": "/path/to/video.mp4"}

        segments = [
            {"start_time": 0.0, "end_time": 10.0},
            {"start_time": 10.0, "end_time": 20.0},
        ]

        # First segment succeeds, second fails
        mock_embeddings = np.random.rand(1, 128)
        mock_doc = {"id": "test_doc"}

        with (
            patch.object(
                generator,
                "_generate_segment_embeddings",
                side_effect=[mock_embeddings, Exception("Segment error")],
            ),
            patch.object(generator, "_create_combined_document", return_value=mock_doc),
            patch.object(generator, "_feed_document", return_value=True),
        ):
            result = generator._process_single_document(video_data, segments)

            assert (
                result.documents_processed == 1
            )  # Still creates document with successful embeddings
            assert result.documents_fed == 1
            assert result.errors == [
                {
                    "segment_id": "test_video_seg_1",
                    "error_type": "Exception",
                    "error": "Segment error",
                }
            ]

    def test_generate_segment_embeddings_chunk_path(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test _generate_segment_embeddings with chunk_path."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )

        segment = {"chunk_path": "/path/to/chunk.mp4"}
        mock_embeddings = np.random.rand(128)

        with patch.object(
            generator, "_generate_chunk_embeddings", return_value=mock_embeddings
        ) as mock_chunk:
            result = generator._generate_segment_embeddings(
                segment, Path("/video.mp4"), {}, "video_seg_0"
            )

            mock_chunk.assert_called_once_with(Path("/path/to/chunk.mp4"))
            np.testing.assert_array_equal(result, mock_embeddings)

    def test_generate_segment_embeddings_video_path(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test _generate_segment_embeddings with video file path."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )

        segment = {"path": "/path/to/video.mp4"}
        mock_embeddings = np.random.rand(128)

        with patch.object(
            generator, "_generate_chunk_embeddings", return_value=mock_embeddings
        ) as mock_chunk:
            result = generator._generate_segment_embeddings(
                segment, Path("/video.mp4"), {}, "video_seg_0"
            )

            mock_chunk.assert_called_once_with(Path("/path/to/video.mp4"))
            np.testing.assert_array_equal(result, mock_embeddings)

    def test_generate_segment_embeddings_image_path(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test _generate_segment_embeddings with image file path."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )

        segment = {"path": "/path/to/frame.jpg"}
        mock_embeddings = np.random.rand(128)

        with patch.object(
            generator, "_generate_frame_embeddings", return_value=mock_embeddings
        ) as mock_frame:
            result = generator._generate_segment_embeddings(
                segment, Path("/video.mp4"), {}, "video_seg_0"
            )

            mock_frame.assert_called_once_with(Path("/path/to/frame.jpg"))
            np.testing.assert_array_equal(result, mock_embeddings)

    def test_generate_segment_embeddings_frame_path(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test _generate_segment_embeddings with frame_path."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )

        segment = {"frame_path": "/path/to/frame.png"}
        mock_embeddings = np.random.rand(128)

        with patch.object(
            generator, "_generate_frame_embeddings", return_value=mock_embeddings
        ) as mock_frame:
            result = generator._generate_segment_embeddings(
                segment, Path("/video.mp4"), {}, "video_seg_0"
            )

            mock_frame.assert_called_once_with(Path("/path/to/frame.png"))
            np.testing.assert_array_equal(result, mock_embeddings)

    def test_generate_segment_embeddings_time_segment(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test _generate_segment_embeddings with time-based segment."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )

        segment = {"start_time": 10.0, "end_time": 20.0}
        mock_embeddings = np.random.rand(128)

        with patch.object(
            generator, "_generate_time_segment_embeddings", return_value=mock_embeddings
        ) as mock_time:
            result = generator._generate_segment_embeddings(
                segment, Path("/video.mp4"), {}, "video_seg_0"
            )

            mock_time.assert_called_once_with(
                Path("/video.mp4"), 10.0, 20.0, segment_id="video_seg_0"
            )
            np.testing.assert_array_equal(result, mock_embeddings)

    def test_generate_segment_embeddings_unknown_type(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """A segment with no path and no time range is malformed input."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )

        segment = {"unknown_field": "unknown_value"}

        with pytest.raises(ValueError) as raised:
            generator._generate_segment_embeddings(
                segment, Path("/video.mp4"), {}, "video_seg_4"
            )

        assert str(raised.value) == (
            "Segment video_seg_4 has no path and no time range: keys ['unknown_field']"
        )

    @patch("torch.no_grad")
    @patch("PIL.Image.open")
    def test_generate_frame_embeddings_success(
        self,
        mock_image_open,
        mock_no_grad,
        frame_based_config,
        mock_logger,
        mock_backend_client,
    ):
        """Test _generate_frame_embeddings successful processing."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )
        generator.model = Mock()
        generator.processor = Mock()
        generator.model.device = "cpu"

        # Mock image and processing. Image.open is used as a context manager
        # now (``with Image.open(...) as image:``) so the mock must support
        # __enter__/__exit__; the converted image is what process_images sees.
        mock_image = Mock()
        mock_image_open.return_value.__enter__ = Mock(
            return_value=mock_image_open.return_value
        )
        mock_image_open.return_value.__exit__ = Mock(return_value=None)
        mock_image_open.return_value.convert.return_value = mock_image

        # Mock processor chain - use real dict for batch inputs
        mock_batch_inputs = {"input_ids": Mock(), "attention_mask": Mock()}
        mock_batch_inputs_wrapper = Mock()
        mock_batch_inputs_wrapper.to.return_value = mock_batch_inputs
        generator.processor.process_images.return_value = mock_batch_inputs_wrapper

        # Mock model output
        mock_embeddings = Mock()
        mock_embeddings.cpu.return_value.to.return_value.numpy.return_value = (
            np.random.rand(1, 128)
        )
        generator.model.return_value = mock_embeddings

        # Mock torch.no_grad as proper context manager
        context_manager = Mock()
        context_manager.__enter__ = Mock(return_value=None)
        context_manager.__exit__ = Mock(return_value=None)
        mock_no_grad.return_value = context_manager

        result = generator._generate_frame_embeddings(Path("/path/to/frame.jpg"))

        assert result is not None
        assert result.shape == (1, 128)
        mock_image_open.assert_called_once_with(Path("/path/to/frame.jpg"))
        generator.processor.process_images.assert_called_once_with([mock_image])

    @patch("PIL.Image.open")
    def test_generate_frame_embeddings_no_model(
        self, mock_image_open, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test _generate_frame_embeddings when model not loaded."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )

        with patch.object(generator, "_load_model") as mock_load:
            with pytest.raises(EmbeddingGenerationError) as excinfo:
                generator._generate_frame_embeddings(Path("/path/to/frame.jpg"))

            mock_load.assert_called_once()
            assert type(excinfo.value) is EmbeddingGenerationError
            assert (
                str(excinfo.value) == "Frame embedding failed for /path/to/frame.jpg: "
                f"model or processor not loaded{_EMPTY_EMBEDDING_CONTEXT}"
            )

    @patch("PIL.Image.open")
    def test_generate_frame_embeddings_error(
        self, mock_image_open, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test _generate_frame_embeddings error handling."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )
        generator.model = Mock()
        generator.processor = Mock()

        mock_image_open.side_effect = Exception("Image load error")

        with pytest.raises(EmbeddingGenerationError) as excinfo:
            generator._generate_frame_embeddings(Path("/path/to/frame.jpg"))

        assert type(excinfo.value) is EmbeddingGenerationError
        assert (
            str(excinfo.value)
            == "Frame embedding failed for /path/to/frame.jpg: Image load error"
            f"{_EMPTY_EMBEDDING_CONTEXT}"
        )
        assert type(excinfo.value.__cause__) is Exception

    def _make_remote_generator(
        self,
        config,
        mock_logger,
        mock_backend_client,
        endpoint_url="http://remote.invalid",
    ):
        """Build a generator whose model/processor is a real
        RemoteInferenceClient so ``_generate_frame_embeddings`` takes the remote
        branch (the only branch that applies document-side token pooling)."""
        from cogniverse_core.common.models.model_loaders import RemoteInferenceClient

        generator = EmbeddingGeneratorImpl(config, mock_logger, mock_backend_client)
        client = RemoteInferenceClient(endpoint_url, logger=mock_logger)
        generator.model = client
        generator.processor = client
        return generator, client

    def test_generate_frame_embeddings_pools_when_factor_set(
        self, frame_based_config, mock_logger, mock_backend_client, tmp_path
    ):
        """Frame remote path pools the multi-vector when token_pool_factor set.

        The pooler clusters by cosine similarity (HierarchicalTokenPooler), so
        30 DISTINCT token rows with pool_factor=3 collapse to ceil(30/3)=10
        clusters -> shape (10, 320). Identical rows would collapse to 1, which
        is why the stub returns distinct (seeded) vectors.
        """
        from PIL import Image as PILImage

        config = {**frame_based_config, "model_config": {"token_pool_factor": 3}}
        generator, client = self._make_remote_generator(
            config, mock_logger, mock_backend_client
        )

        rng = np.random.default_rng(0)
        tokens = rng.standard_normal((1, 30, 320)).astype(np.float32)

        frame_path = tmp_path / "frame.png"
        PILImage.new("RGB", (8, 8), (10, 20, 30)).save(frame_path)

        with patch.object(
            client, "process_images", return_value={"embeddings": tokens}
        ) as mock_proc:
            result = generator._generate_frame_embeddings(frame_path)

        mock_proc.assert_called_once()
        assert result is not None
        assert result.shape == (10, 320)
        assert result.dtype == np.float32

    @pytest.mark.colpali
    @pytest.mark.parametrize("profile_name", sorted(COLPALI_PROFILES))
    def test_shipped_profiles_store_every_document_token(
        self, profile_name, mock_logger, mock_backend_client, tmp_path
    ):
        """The shipped profiles declare token_pool_factor 1 under model_config,
        the nesting BackendProfileConfig hands the generator: a frame of 227
        tokens (a 640x360 frame) is fed with all 227, float and binary, exactly
        as a generator configured without pooling feeds it."""
        import json

        from PIL import Image as PILImage

        from cogniverse_foundation.config.unified_config import BackendProfileConfig
        from cogniverse_vespa.embedding_processor import VespaEmbeddingProcessor

        repo = Path(__file__).resolve().parents[3]
        shipped = json.loads((repo / "configs/config.json").read_text())
        profile = BackendProfileConfig.from_dict(
            profile_name, shipped["backend"]["profiles"][profile_name]
        ).to_dict()
        unpooled_profile = {k: v for k, v in profile.items() if k != "model_config"}
        rng = np.random.default_rng(0)
        tokens = rng.standard_normal((227, 320)).astype(np.float32)
        frame_path = tmp_path / "frame.png"
        PILImage.new("RGB", (8, 8), (10, 20, 30)).save(frame_path)

        fed, factors = {}, {}
        for name, config in (("shipped", profile), ("unpooled", unpooled_profile)):
            generator, client = self._make_remote_generator(
                config, mock_logger, mock_backend_client
            )
            with patch.object(
                client, "process_images", return_value={"embeddings": tokens}
            ):
                embeddings = generator._generate_frame_embeddings(frame_path)
            document = generator._create_segment_document(
                "video", {"start_time": 0.0, "end_time": 1.0}, 0, 1, embeddings
            )
            factors[name] = generator._token_pool_factor
            fed[name] = VespaEmbeddingProcessor(
                schema_name=profile["schema_name"], single_vector=False
            ).process_embeddings(document.embeddings["embedding"]["data"])

        assert factors == {"shipped": 1, "unpooled": None}
        assert len(fed["shipped"]["embedding"]) == 227
        assert len(fed["shipped"]["embedding_binary"]) == 227
        assert fed["shipped"] == fed["unpooled"]

    def test_generate_frame_embeddings_no_pooling_without_factor(
        self, frame_based_config, mock_logger, mock_backend_client, tmp_path
    ):
        """Control: with no token_pool_factor, the remote path is unpooled."""
        from PIL import Image as PILImage

        generator, client = self._make_remote_generator(
            frame_based_config, mock_logger, mock_backend_client
        )

        rng = np.random.default_rng(0)
        tokens = rng.standard_normal((1, 30, 320)).astype(np.float32)

        frame_path = tmp_path / "frame.png"
        PILImage.new("RGB", (8, 8), (10, 20, 30)).save(frame_path)

        with patch.object(
            client, "process_images", return_value={"embeddings": tokens}
        ):
            result = generator._generate_frame_embeddings(frame_path)

        assert result is not None
        assert result.shape == (30, 320)

    @patch("PIL.Image.fromarray")
    @patch("cv2.cvtColor")
    @patch("cv2.VideoCapture")
    def test_generate_chunk_embeddings_pools_when_factor_set(
        self,
        mock_video_capture,
        mock_cvt_color,
        mock_from_array,
        frame_based_config,
        mock_logger,
        mock_backend_client,
    ):
        """Chunk remote path pools the per-chunk multi-vector when the factor
        is set.

        The remote client returns [N_frames, T, D]; the method mean-pools over
        the frame dim to a 2D (T, D) multi-vector, which is then token-pooled.
        30 DISTINCT token rows + pool_factor=3 -> ceil(30/3)=10 clusters.
        """
        config = {
            **frame_based_config,
            "fps": 1.0,
            "embedding_type": "multi_vector",
            "model_loader": "colqwen",
            "model_config": {"token_pool_factor": 3},
        }
        generator, client = self._make_remote_generator(
            config, mock_logger, mock_backend_client
        )
        generator.model_name = "colqwen_test"

        mock_cap = Mock()
        mock_cap.get.side_effect = [25.0, 100]  # fps, total_frames
        mock_cap.read.return_value = (True, np.zeros((8, 8, 3), dtype=np.uint8))
        mock_video_capture.return_value = mock_cap
        mock_cvt_color.return_value = np.zeros((8, 8, 3), dtype=np.uint8)
        mock_from_array.return_value = Mock()

        # Single extracted frame -> [1, 30, 320]; mean(axis=0) -> (30, 320).
        rng = np.random.default_rng(0)
        tokens = rng.standard_normal((1, 30, 320)).astype(np.float32)

        with patch.object(
            client, "process_images", return_value={"embeddings": tokens}
        ):
            result = generator._generate_chunk_embeddings(Path("/path/to/chunk.mp4"))

        assert result is not None
        assert result.shape == (10, 320)
        assert result.dtype == np.float32

    @patch("cogniverse_core.common.models.get_or_load_model")
    @patch("subprocess.run")
    def test_generate_chunk_embeddings_segment_embedder_single_vector_not_pooled(
        self,
        mock_subprocess,
        mock_get_or_load_model,
        frame_based_config,
        mock_logger,
        mock_backend_client,
    ):
        """A single-vector chunk return from the segment embedder is never pooled, even
        when token_pool_factor is set — pooling a single vector is corrupting.

        The shape guard (ndim == 2 and shape[0] > 1) protects it.
        """
        mock_get_or_load_model.return_value = (Mock(), None)
        config = {
            **frame_based_config,
            "embedding_type": "multi_vector",
            "model_loader": "embeddinggemma2",
            "model_config": {"token_pool_factor": 3},
        }
        generator = EmbeddingGeneratorImpl(config, mock_logger, mock_backend_client)
        generator.segment_loader = Mock()

        mock_result = Mock()
        mock_result.returncode = 0
        mock_result.stdout = "30.0"
        mock_subprocess.return_value = mock_result

        rng = np.random.default_rng(1)
        single_vector = rng.standard_normal((768,)).astype(np.float32)
        generator.segment_loader.process_video_segment.return_value = {
            "embeddings_np": single_vector
        }

        result = generator._generate_chunk_embeddings(Path("/path/to/chunk.mp4"))

        assert result is not None
        assert result.shape == (768,)
        np.testing.assert_array_equal(result, single_vector)

    @patch("cogniverse_core.common.models.get_or_load_model")
    @patch("torch.no_grad")
    @patch("cv2.cvtColor")
    @patch("PIL.Image.fromarray")
    @patch("cv2.VideoCapture")
    def test_generate_chunk_embeddings_colqwen(
        self,
        mock_video_capture,
        mock_from_array,
        mock_cvt_color,
        mock_no_grad,
        mock_get_model,
        frame_based_config,
        mock_logger,
        mock_backend_client,
    ):
        """Test _generate_chunk_embeddings with ColQwen model."""
        mock_get_model.return_value = (Mock(), Mock())
        config = {
            **frame_based_config,
            "fps": 1.0,
            "embedding_type": "multi_vector",
            "model_loader": "colqwen",
        }
        generator = EmbeddingGeneratorImpl(config, mock_logger, mock_backend_client)
        generator.model_name = "colqwen_test"
        generator.model = Mock()
        generator.processor = Mock()
        generator.model.device = "cpu"

        # Mock video capture
        mock_cap = Mock()
        mock_cap.get.side_effect = [25.0, 100]  # fps, total_frames
        mock_cap.read.return_value = (True, np.random.rand(100, 100, 3))
        mock_video_capture.return_value = mock_cap

        # Mock image processing
        mock_pil_image = Mock()
        mock_from_array.return_value = mock_pil_image
        mock_cvt_color.return_value = np.random.rand(100, 100, 3)

        # Mock batch processing - use real dict for batch inputs
        mock_batch_inputs = {"input_ids": Mock(), "attention_mask": Mock()}
        mock_batch_inputs_wrapper = Mock()
        mock_batch_inputs_wrapper.to.return_value = mock_batch_inputs
        generator.processor.process_images.return_value = mock_batch_inputs_wrapper

        # Mock model output
        mock_embeddings = Mock()
        mock_embeddings.cpu.return_value.numpy.return_value = np.random.rand(10, 128)
        generator.model.return_value = mock_embeddings

        # Mock torch.no_grad as proper context manager
        context_manager = Mock()
        context_manager.__enter__ = Mock(return_value=None)
        context_manager.__exit__ = Mock(return_value=None)
        mock_no_grad.return_value = context_manager

        result = generator._generate_chunk_embeddings(Path("/path/to/chunk.mp4"))

        assert result is not None
        assert result.shape == (128,)  # Averaged across frames
        mock_cap.release.assert_called_once()

    @patch("cogniverse_core.common.models.get_or_load_model")
    @patch("torch.no_grad")
    @patch("cv2.cvtColor")
    @patch("PIL.Image.fromarray")
    @patch("cv2.VideoCapture")
    def test_chunk_path_lazy_loads_colqwen_model(
        self,
        mock_video_capture,
        mock_from_array,
        mock_cvt_color,
        mock_no_grad,
        mock_get_model,
        frame_based_config,
        mock_logger,
        mock_backend_client,
    ):
        """The chunk path must lazy-load ColQwen, exactly like the frame path.

        ColQwen/ColPali defer loading past __init__ (``_should_load_model``);
        the chunk path uses ``self.model``/``self.processor``, so it must trigger
        ``_load_model`` on first use. Without the guard ``self.model`` stays
        ``None`` → ``process_images`` on ``None`` → a ColQwen chunk profile
        feeds zero documents and every video is marked failed. This differs from
        ``test_generate_chunk_embeddings_colqwen``, which pre-sets the model and
        so cannot catch a missing load. Here the model is left unloaded and the
        guard is what populates it.
        """
        fake_model = Mock()
        fake_model.device = "cpu"
        fake_processor = Mock()
        mock_get_model.return_value = (fake_model, fake_processor)

        config = {
            **frame_based_config,
            "fps": 1.0,
            "embedding_type": "multi_vector",
            "model_loader": "colqwen",
        }
        generator = EmbeddingGeneratorImpl(config, mock_logger, mock_backend_client)
        generator.model_name = "colqwen_test"

        # Precondition: ColQwen defers the load, so __init__ leaves these None.
        assert generator.model is None
        assert generator.processor is None
        assert mock_get_model.call_count == 0

        mock_cap = Mock()
        mock_cap.get.side_effect = [25.0, 100]  # fps, total_frames
        mock_cap.read.return_value = (True, np.random.rand(100, 100, 3))
        mock_video_capture.return_value = mock_cap
        mock_from_array.return_value = Mock()
        mock_cvt_color.return_value = np.random.rand(100, 100, 3)

        batch_inputs = {"input_ids": Mock()}
        wrapper = Mock()
        wrapper.to.return_value = batch_inputs
        fake_processor.process_images.return_value = wrapper
        embs = Mock()
        embs.cpu.return_value.numpy.return_value = np.random.rand(10, 128)
        fake_model.return_value = embs
        ctx = Mock()
        ctx.__enter__ = Mock(return_value=None)
        ctx.__exit__ = Mock(return_value=None)
        mock_no_grad.return_value = ctx

        result = generator._generate_chunk_embeddings(Path("/path/to/chunk.mp4"))

        # The guard fired exactly once and populated the model from the chunk
        # path; embeddings were produced (not the zero-document failure).
        mock_get_model.assert_called_once()
        assert generator.model is fake_model
        assert generator.processor is fake_processor
        assert result is not None
        assert result.shape == (128,)

    @patch("cogniverse_core.common.models.get_or_load_model")
    @patch("torch.no_grad")
    @patch("cv2.cvtColor")
    @patch("PIL.Image.fromarray")
    def test_time_segment_path_lazy_loads_colqwen_model(
        self,
        mock_from_array,
        mock_cvt_color,
        mock_no_grad,
        mock_get_model,
        frame_based_config,
        mock_logger,
        mock_backend_client,
    ):
        """The time-segment path must lazy-load ColQwen, like the frame path.

        Time-based (single-vector) segments with a ColQwen/ColPali loader take
        the non-segment-embedder branch, which uses ``self.model``/``self.processor``.
        Without the guard the model stays ``None`` and the segment yields no
        embedding. This pins that ``_load_model`` fires from this path too.
        """
        fake_model = Mock()
        fake_model.device = "cpu"
        fake_processor = Mock()
        mock_get_model.return_value = (fake_model, fake_processor)

        config = {
            **frame_based_config,
            "fps": 1.0,
            "embedding_type": "multi_vector",
            "model_loader": "colqwen",
        }
        generator = EmbeddingGeneratorImpl(config, mock_logger, mock_backend_client)
        generator.model_name = "colqwen_test"

        assert generator.model is None
        assert generator.segment_loader is None  # frame-extraction branch

        mock_cap = Mock()
        mock_cap.get.return_value = 25.0  # fps
        mock_cap.read.return_value = (True, np.random.rand(100, 100, 3))
        generator._get_video_capture = Mock(return_value=mock_cap)
        mock_from_array.return_value = Mock()
        mock_cvt_color.return_value = np.random.rand(100, 100, 3)

        batch_inputs = {"input_ids": Mock()}
        wrapper = Mock()
        wrapper.to.return_value = batch_inputs
        fake_processor.process_images.return_value = wrapper
        embs = Mock()
        embs.cpu.return_value.numpy.return_value = np.random.rand(10, 128)
        fake_model.return_value = embs
        ctx = Mock()
        ctx.__enter__ = Mock(return_value=None)
        ctx.__exit__ = Mock(return_value=None)
        mock_no_grad.return_value = ctx

        result = generator._generate_time_segment_embeddings(
            Path("/path/to/video.mp4"), 0.0, 30.0, segment_id="video_seg_0"
        )

        mock_get_model.assert_called_once()
        assert generator.model is fake_model
        assert generator.processor is fake_processor
        assert result is not None
        assert result.shape == (128,)

    @patch("cogniverse_core.common.models.get_or_load_model")
    @patch("subprocess.run")
    def test_generate_chunk_embeddings_embeddinggemma2(
        self,
        mock_subprocess,
        mock_get_or_load_model,
        mock_logger,
        mock_backend_client,
    ):
        """Test _generate_chunk_embeddings with EmbeddingGemma 2."""
        # Constructor calls ``get_or_load_model`` for model_loader=embeddinggemma2;
        # the mock stands in for the remote vllm_omni_embed client so the test
        # needs no network.
        mock_get_or_load_model.return_value = (Mock(), None)
        segment_config = {
            "schema_name": "test_schema",
            "embedding_model": "test_model",
            "storage_mode": "multi_doc",
            "embedding_type": "single_vector",
            "model_loader": "embeddinggemma2",
        }
        generator = EmbeddingGeneratorImpl(
            segment_config, mock_logger, mock_backend_client
        )
        generator.segment_loader = Mock()

        # Mock ffprobe output
        mock_result = Mock()
        mock_result.returncode = 0
        mock_result.stdout = "30.5"
        mock_subprocess.return_value = mock_result

        # Mock the remote segment embedding
        mock_embeddings = np.random.rand(768)
        generator.segment_loader.process_video_segment.return_value = {
            "embeddings_np": mock_embeddings
        }

        result = generator._generate_chunk_embeddings(Path("/path/to/chunk.mp4"))

        np.testing.assert_array_equal(result, mock_embeddings)
        generator.segment_loader.process_video_segment.assert_called_once_with(
            Path("/path/to/chunk.mp4"), 0, 30.5
        )

    def test_generate_chunk_embeddings_empty_chunk_raises(
        self, frame_based_config, mock_logger, mock_backend_client, tmp_path
    ):
        """Empty or unreadable chunks fail with the chunk path and frame count."""
        config = {
            **frame_based_config,
            "embedding_type": "multi_vector",
            "model_loader": "colqwen",
        }
        generator = EmbeddingGeneratorImpl(config, mock_logger, mock_backend_client)
        generator.model = Mock()
        generator.processor = Mock()

        corrupt_chunk = tmp_path / "corrupt.mp4"
        corrupt_chunk.write_bytes(b"")

        with pytest.raises(EmbeddingGenerationError) as excinfo:
            generator._generate_chunk_embeddings(corrupt_chunk)

        assert type(excinfo.value) is EmbeddingGenerationError
        assert (
            str(excinfo.value) == f"Chunk embedding failed for {corrupt_chunk}: "
            f"no readable frames extracted (frame_count=0){_EMPTY_EMBEDDING_CONTEXT}"
        )

    @pytest.mark.requires_ffmpeg
    def test_generate_chunk_embeddings_real_chunk_samples_expected_frames(
        self, frame_based_config, mock_logger, mock_backend_client, tmp_path
    ):
        """Real ffmpeg chunking yields the exact sampled frame count."""
        chunk_path = _make_two_second_chunk(tmp_path)
        frame_count, interval, sampled_count = _sampled_frame_count(chunk_path)
        assert frame_count == 61
        assert interval == 59
        assert sampled_count == 2

        config = {
            **frame_based_config,
            "embedding_type": "multi_vector",
            "model_loader": "colqwen",
        }
        generator, client = self._make_remote_generator(
            config,
            mock_logger,
            mock_backend_client,
            endpoint_url="http://127.0.0.1:0",
        )
        generator.model_name = "colqwen_test"

        with _chunk_embedding_server(
            lambda body: (
                200,
                {
                    "embeddings": [
                        [[float(i)] * 3 for _ in range(2)]
                        for i in range(len(body["images"]))
                    ]
                },
            )
        ) as (base_url, requests_seen):
            client.endpoint_url = base_url
            result = generator._generate_chunk_embeddings(chunk_path)

        assert len(requests_seen) == 1
        assert len(requests_seen[0]["images"]) == 2
        np.testing.assert_array_equal(
            result,
            np.full((2, 3), 0.5, dtype=np.float32),
        )

    @pytest.mark.requires_ffmpeg
    def test_generate_chunk_embeddings_remote_500_raises(
        self, frame_based_config, mock_logger, mock_backend_client, tmp_path
    ):
        """Remote 500s surface the chunk path, endpoint, and HTTP status."""
        chunk_path = _make_two_second_chunk(tmp_path)
        config = {
            **frame_based_config,
            "embedding_type": "multi_vector",
            "model_loader": "colqwen",
        }
        generator, client = self._make_remote_generator(
            config,
            mock_logger,
            mock_backend_client,
            endpoint_url="http://127.0.0.1:0",
        )
        generator.model_name = "colqwen_test"

        with _chunk_embedding_server(lambda body: (500, {"error": "boom"})) as (
            base_url,
            requests_seen,
        ):
            client.endpoint_url = base_url
            with pytest.raises(EmbeddingGenerationError) as excinfo:
                generator._generate_chunk_embeddings(chunk_path)

        assert len(requests_seen[0]["images"]) == 2
        assert type(excinfo.value) is EmbeddingGenerationError
        assert (
            str(excinfo.value)
            == f"Chunk embedding failed for {chunk_path} via {base_url}: "
            f"HTTPError: 500 Server Error: Internal Server Error for url: "
            f"{base_url}/v1/embeddings{_EMPTY_EMBEDDING_CONTEXT}"
        )
        assert type(excinfo.value.__cause__) is requests.HTTPError

    @pytest.mark.requires_ffmpeg
    def test_generate_chunk_embeddings_remote_wrong_shape_raises(
        self, frame_based_config, mock_logger, mock_backend_client, tmp_path
    ):
        """Remote payloads with the wrong shape fail explicitly."""
        chunk_path = _make_two_second_chunk(tmp_path)
        config = {
            **frame_based_config,
            "embedding_type": "multi_vector",
            "model_loader": "colqwen",
        }
        generator, client = self._make_remote_generator(
            config,
            mock_logger,
            mock_backend_client,
            endpoint_url="http://127.0.0.1:0",
        )
        generator.model_name = "colqwen_test"

        with _chunk_embedding_server(
            lambda body: (200, {"embeddings": [1.0, 2.0, 3.0]})
        ) as (base_url, requests_seen):
            client.endpoint_url = base_url
            with pytest.raises(EmbeddingGenerationError) as excinfo:
                generator._generate_chunk_embeddings(chunk_path)

        assert len(requests_seen) == 1
        assert type(excinfo.value) is EmbeddingGenerationError
        assert (
            str(excinfo.value)
            == f"Chunk embedding failed for {chunk_path} via {base_url}: "
            f"unexpected shape (3,){_EMPTY_EMBEDDING_CONTEXT}"
        )

    @pytest.mark.requires_ffmpeg
    def test_time_segment_service_failure_raises_naming_the_segment(
        self, mock_logger, mock_backend_client
    ):
        """A 503 from the segment embedding service raises with the segment
        id and the HTTP cause; the segment is never returned as no vector."""
        with _chunk_embedding_server(lambda body: (503, {"error": "overloaded"})) as (
            base_url,
            requests_seen,
        ):
            generator = EmbeddingGeneratorImpl(
                {
                    "embedding_model": "google/embeddinggemma-2",
                    "model_loader": "embeddinggemma2",
                    "remote_inference_url": base_url,
                    "modalities": ["video"],
                    "schema_name": "video_embeddinggemma2_sv_chunk_6s",
                },
                mock_logger,
                mock_backend_client,
            )
            with pytest.raises(EmbeddingGenerationError) as raised:
                generator._generate_time_segment_embeddings(
                    _SAMPLE_VIDEO, 0.0, 2.0, segment_id="clip_seg_3"
                )

        assert raised.value.segment_id == "clip_seg_3"
        assert str(raised.value) == (
            f"Time segment embedding failed for {_SAMPLE_VIDEO}: "
            f"InferenceServiceUnavailableError: vllm_omni_embed at {base_url} "
            f'failed (503): {{"error": "overloaded"}} (Context: '
            "segment_id=clip_seg_3, model_name=None, segment_count=None, "
            "embedding_type=None)"
        )
        http_error = raised.value.__cause__.__cause__
        assert type(http_error) is requests.HTTPError
        assert http_error.response.status_code == 503
        # One attempt at the client: the ingestion pipeline retries a segment.
        assert [
            body["messages"][0]["content"][0]["type"] for body in requests_seen
        ] == ["video_url"]

    def test_generate_time_segment_embeddings_segment_embedder(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test _generate_time_segment_embeddings with a remote segment embedder."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )
        generator.segment_loader = Mock()

        mock_embeddings = np.random.rand(768)
        generator.segment_loader.process_video_segment.return_value = {
            "embeddings_np": mock_embeddings
        }

        result = generator._generate_time_segment_embeddings(
            Path("/video.mp4"), 10.0, 20.0, segment_id="video_seg_1"
        )

        np.testing.assert_array_equal(result, mock_embeddings)
        generator.segment_loader.process_video_segment.assert_called_once_with(
            Path("/video.mp4"), 10.0, 20.0
        )

    def test_generate_time_segment_embeddings_segment_embedder_no_result(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test _generate_time_segment_embeddings with the segment embedder returning no result."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )
        generator.segment_loader = Mock()
        generator.segment_loader.process_video_segment.return_value = None

        with pytest.raises(EmbeddingGenerationError) as raised:
            generator._generate_time_segment_embeddings(
                Path("/video.mp4"), 10.0, 20.0, segment_id="video_seg_1"
            )

        assert raised.value.segment_id == "video_seg_1"
        assert str(raised.value) == (
            "Time segment embedding failed for /video.mp4: "
            f"{frame_based_config['model_loader']} returned no embeddings "
            "(Context: segment_id=video_seg_1, model_name=None, "
            "segment_count=None, embedding_type=None)"
        )

    @patch("torch.no_grad")
    @patch("cv2.cvtColor")
    @patch("PIL.Image.fromarray")
    @patch("cv2.VideoCapture")
    def test_generate_time_segment_embeddings_other_models(
        self,
        mock_video_capture,
        mock_from_array,
        mock_cvt_color,
        mock_no_grad,
        frame_based_config,
        mock_logger,
        mock_backend_client,
    ):
        """Test _generate_time_segment_embeddings with other models."""
        config = {**frame_based_config, "fps": 2.0}
        generator = EmbeddingGeneratorImpl(config, mock_logger, mock_backend_client)
        generator.model = Mock()
        generator.processor = Mock()
        generator.model.device = "cpu"

        # Mock video capture
        mock_cap = Mock()
        mock_cap.get.return_value = 30.0  # fps
        mock_cap.read.return_value = (True, np.random.rand(100, 100, 3))
        mock_video_capture.return_value = mock_cap

        # Mock image processing
        mock_pil_image = Mock()
        mock_from_array.return_value = mock_pil_image
        mock_cvt_color.return_value = np.random.rand(100, 100, 3)

        # Mock batch processing - use real dict for batch inputs
        mock_batch_inputs = {"input_ids": Mock(), "attention_mask": Mock()}
        mock_batch_inputs_wrapper = Mock()
        mock_batch_inputs_wrapper.to.return_value = mock_batch_inputs
        generator.processor.process_images.return_value = mock_batch_inputs_wrapper

        # Mock model output
        mock_embeddings = Mock()
        mock_embeddings.cpu.return_value.numpy.return_value = np.random.rand(5, 128)
        generator.model.return_value = mock_embeddings

        # Mock torch.no_grad as proper context manager
        context_manager = Mock()
        context_manager.__enter__ = Mock(return_value=None)
        context_manager.__exit__ = Mock(return_value=None)
        mock_no_grad.return_value = context_manager

        result = generator._generate_time_segment_embeddings(
            Path("/video.mp4"), 10.0, 20.0, segment_id="video_seg_1"
        )

        assert result is not None
        assert result.shape == (128,)  # Averaged across frames

        # The capture is cached for reuse across the video's segments —
        # reopening per segment paid container parsing every time. A second
        # segment must reuse the same capture, and release happens when the
        # generator finishes the video.
        mock_cap.isOpened.return_value = True
        generator._generate_time_segment_embeddings(
            Path("/video.mp4"), 20.0, 30.0, segment_id="video_seg_2"
        )
        assert mock_video_capture.call_count == 1, "capture must be reused"
        mock_cap.release.assert_not_called()
        generator._release_video_capture()
        mock_cap.release.assert_called_once()

    @patch("cv2.VideoCapture")
    def test_generate_time_segment_embeddings_no_frames(
        self, mock_video_capture, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test _generate_time_segment_embeddings when no frames extracted."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )
        generator.model = Mock()
        generator.processor = Mock()

        # Mock video capture with no frames
        mock_cap = Mock()
        mock_cap.get.return_value = 30.0
        mock_cap.read.return_value = (False, None)
        mock_video_capture.return_value = mock_cap

        with pytest.raises(EmbeddingGenerationError) as raised:
            generator._generate_time_segment_embeddings(
                Path("/video.mp4"), 10.0, 20.0, segment_id="video_seg_1"
            )

        assert raised.value.segment_id == "video_seg_1"
        assert str(raised.value) == (
            "Time segment embedding failed for /video.mp4: no readable frames "
            "between 10.0s and 20.0s (Context: segment_id=video_seg_1, "
            "model_name=None, segment_count=None, embedding_type=None)"
        )

    def test_extract_segments_document_files(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test _extract_segments with document_files key."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )
        doc_files = [
            {"document_id": "doc1", "extracted_text": "Hello", "path": "/a.txt"},
            {"document_id": "doc2", "extracted_text": "World", "path": "/b.md"},
        ]
        segments = generator._extract_segments({"document_files": doc_files})
        assert len(segments) == 2
        assert segments[0]["document_id"] == "doc1"
        assert segments[1]["extracted_text"] == "World"

    def test_extract_segments_audio_files(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test _extract_segments with audio_files key."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )
        audio_files = [
            {"audio_id": "clip1", "path": "/a.mp3"},
            {"audio_id": "clip2", "path": "/b.wav"},
        ]
        segments = generator._extract_segments({"audio_files": audio_files})
        assert len(segments) == 2
        assert segments[0]["audio_id"] == "clip1"

    def test_generate_embeddings_dispatches_document_content(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test generate_embeddings dispatches to _process_document_segments."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )
        doc_files = [{"document_id": "d1", "extracted_text": "x", "path": "/a.txt"}]
        video_data = {"video_id": "test", "document_files": doc_files}

        expected = EmbeddingResult(
            video_id="test",
            total_documents=1,
            documents_processed=1,
            documents_fed=1,
            processing_time=0,
            errors=[],
            metadata={},
        )
        with patch.object(
            generator, "_process_document_segments", return_value=expected
        ) as mock_doc:
            result = generator.generate_embeddings(video_data, Path("/tmp"))
            mock_doc.assert_called_once_with(video_data, doc_files)
            assert result.video_id == "test"

    def test_generate_embeddings_dispatches_audio_content(
        self, frame_based_config, mock_logger, mock_backend_client
    ):
        """Test generate_embeddings dispatches to _process_audio_segments."""
        generator = EmbeddingGeneratorImpl(
            frame_based_config, mock_logger, mock_backend_client
        )
        audio_files = [{"audio_id": "a1", "path": "/a.mp3"}]
        video_data = {"video_id": "test", "audio_files": audio_files}

        expected = EmbeddingResult(
            video_id="test",
            total_documents=1,
            documents_processed=1,
            documents_fed=1,
            processing_time=0,
            errors=[],
            metadata={},
        )
        with patch.object(
            generator, "_process_audio_segments", return_value=expected
        ) as mock_audio:
            result = generator.generate_embeddings(video_data, Path("/tmp"))
            mock_audio.assert_called_once_with(video_data, audio_files)
            assert result.video_id == "test"

    @patch("cogniverse_core.common.models.get_or_load_model")
    def test_load_model_colbert(self, mock_get_model, mock_logger, mock_backend_client):
        """Test _load_model loads ColBERT model when model name contains 'colbert'."""
        config = {
            "schema_name": "document_text",
            "embedding_model": "lightonai/Reason-ModernColBERT",
            "embedding_type": "multi_vector",
            "model_loader": "colbert",
        }
        mock_colbert = Mock()
        mock_get_model.return_value = (mock_colbert, None)

        generator = EmbeddingGeneratorImpl(config, mock_logger, mock_backend_client)

        assert generator.colbert_model == mock_colbert
        assert generator.model is None
        assert generator.segment_loader is None
        mock_get_model.assert_called_once_with(
            "lightonai/Reason-ModernColBERT", config, mock_logger
        )

    @patch("cogniverse_core.common.models.get_or_load_model")
    def test_load_model_audio_dual(
        self, mock_get_model, mock_logger, mock_backend_client
    ):
        """Test _load_model loads ColBERT for semantic when model_loader is colbert with semantic_model."""
        config = {
            "schema_name": "audio_content",
            "embedding_model": "laion/clap-htsat-unfused",
            "embedding_type": "multi_vector",
            "model_loader": "colbert",
            "semantic_model": "lightonai/Reason-ModernColBERT",
        }
        mock_colbert = Mock()
        mock_get_model.return_value = (mock_colbert, None)

        generator = EmbeddingGeneratorImpl(config, mock_logger, mock_backend_client)

        assert generator.colbert_model == mock_colbert
        assert generator.model is None
        mock_get_model.assert_called_once_with(
            "lightonai/Reason-ModernColBERT", config, mock_logger
        )

    def test_process_document_segments_calls_colbert(
        self, mock_logger, mock_backend_client
    ):
        """Test _process_document_segments uses ColBERT model to encode text."""
        config = {
            "schema_name": "document_text",
            "embedding_model": "lightonai/Reason-ModernColBERT",
            "embedding_type": "multi_vector",
            "model_loader": "colpali",
        }
        generator = EmbeddingGeneratorImpl(config, mock_logger, mock_backend_client)

        mock_colbert = Mock()
        mock_colbert.encode.return_value = [np.random.rand(10, 128)]
        mock_colbert.text_windows.side_effect = lambda texts: [
            [(0, len(text))] for text in texts
        ]
        generator.colbert_model = mock_colbert
        mock_backend_client.ingest_documents.return_value = {"success_count": 1}

        doc_files = [
            {
                "document_id": "doc1",
                "filename": "readme.txt",
                "path": "/tmp/readme.txt",
                "document_type": "txt",
                "extracted_text": "This is test document content.",
            }
        ]
        video_data = {"video_id": "content_dir", "document_files": doc_files}

        result = generator._process_document_segments(video_data, doc_files)

        assert result.documents_processed == 1
        assert result.documents_fed == 1
        mock_colbert.encode.assert_called_once_with(
            ["readme.txt\nThis is test document content."], is_query=False
        )
        mock_backend_client.ingest_documents.assert_called_once()

    def test_process_document_segments_empty_text_raises(
        self, mock_logger, mock_backend_client
    ):
        """Test _process_document_segments raises on empty text."""
        config = {
            "embedding_type": "multi_vector",
            "embedding_model": "test_model",
            "model_loader": "colpali",
        }
        generator = EmbeddingGeneratorImpl(config, mock_logger, mock_backend_client)
        generator.colbert_model = Mock()

        doc_files = [
            {
                "document_id": "d1",
                "filename": "empty.txt",
                "path": "/tmp/e.txt",
                "extracted_text": "   ",
            }
        ]
        result = generator._process_document_segments(
            {"video_id": "test", "document_files": doc_files}, doc_files
        )
        assert result.documents_processed == 0
        assert len(result.errors) == 1
        assert result.errors[0] == {
            "segment_id": "test_d1",
            "error_type": "ValueError",
            "error": "Document 'empty.txt' has no extracted text.",
        }


@pytest.mark.unit
@pytest.mark.ci_safe
class TestModelLoaderFactoryModelLoader:
    """Test ModelLoaderFactory dispatches on model_loader from config."""

    def test_colbert_loader(self):
        from cogniverse_core.common.models.model_loaders import (
            ColBERTModelLoader,
            ModelLoaderFactory,
        )

        loader = ModelLoaderFactory.create_loader(
            "lightonai/Reason-ModernColBERT",
            {"model_loader": "colbert"},
            None,
        )
        assert isinstance(loader, ColBERTModelLoader)

    def test_colpali_loader(self):
        from cogniverse_core.common.models.model_loaders import (
            ColPaliModelLoader,
            ModelLoaderFactory,
        )

        loader = ModelLoaderFactory.create_loader(
            "TomoroAI/tomoro-colqwen3-embed-4b",
            {"model_loader": "colpali"},
            None,
        )
        assert isinstance(loader, ColPaliModelLoader)

    def test_colqwen_loader(self):
        from cogniverse_core.common.models.model_loaders import (
            ColQwenModelLoader,
            ModelLoaderFactory,
        )

        loader = ModelLoaderFactory.create_loader(
            "vidore/colqwen-omni-v0.1",
            {"model_loader": "colqwen"},
            None,
        )
        assert isinstance(loader, ColQwenModelLoader)

    def test_embeddinggemma2_loader(self):
        from cogniverse_core.common.models.model_loaders import (
            ModelLoaderFactory,
            RemoteEmbeddingGemma2Loader,
        )

        loader = ModelLoaderFactory.create_loader(
            "google/embeddinggemma-2",
            {
                "model_loader": "embeddinggemma2",
                "remote_inference_url": "http://localhost:9999",
                "modalities": ["video", "audio"],
            },
            None,
        )
        assert isinstance(loader, RemoteEmbeddingGemma2Loader)

    def test_missing_model_loader_raises(self):
        from cogniverse_core.common.models.model_loaders import ModelLoaderFactory

        with pytest.raises(ValueError, match="must contain 'model_loader'"):
            ModelLoaderFactory.create_loader("some-model", {}, None)

    def test_unknown_model_loader_raises(self):
        from cogniverse_core.common.models.model_loaders import ModelLoaderFactory

        with pytest.raises(ValueError, match="Unknown model_loader='bogus'"):
            ModelLoaderFactory.create_loader(
                "some-model", {"model_loader": "bogus"}, None
            )


class _StubColbert:
    """Minimal ColBERT stand-in: returns a multi-vector (T, 128) per text."""

    def encode(self, texts, is_query=False):
        return [np.random.rand(6, 128).astype(np.float32) for _ in texts]

    def text_windows(self, texts):
        return [[(0, len(text))] for text in texts]


class _CapturingBackend:
    """Records the Documents fed so they can be run through the prod mapping."""

    def __init__(self):
        self.docs = []
        self.schema_name = None

    def ingest_documents(self, docs, schema_name):
        self.docs.extend(docs)
        self.schema_name = schema_name
        return {"success_count": len(docs)}


@pytest.mark.integration
class TestCodeSegmentIngestion:
    """Code ingestion (`cogniverse index --type code`, schema code_lateon_mv).

    Guards the CRIT that crashed pipeline construction (code_file unhandled)
    and the cross-layer drop that yielded zero documents: code chunks must
    flow dispatch -> _extract_segments -> _process_code_segments -> Documents
    whose fields map onto the real code schema (validated via the production
    VespaPyClient.process mapping — a field-name mismatch would 400 on Vespa).
    """

    CODE_SCHEMA = "code_lateon_mv"

    def _make_generator(self, backend):
        config = {
            "schema_name": self.CODE_SCHEMA,
            "embedding_model": "lightonai/LateOn-Code-edge",
            "model_loader": "colpali",  # lazy — skip model load at init
            "storage_mode": "multi_doc",
        }
        gen = EmbeddingGeneratorImpl(config, Mock(), backend)
        gen.colbert_model = _StubColbert()
        return gen

    def test_extract_segments_returns_code_files(self):
        gen = self._make_generator(_CapturingBackend())
        segs = [{"document_id": "m_foo_1", "extracted_text": "def foo(): pass"}]
        assert gen._extract_segments({"code_files": segs}) == segs

    def test_dispatch_maps_code_chunks_onto_code_schema(self, tmp_path):
        backend = _CapturingBackend()
        gen = self._make_generator(backend)
        segments = [
            {
                "document_id": "mymodule_foo_1",
                "file_index": 0,
                "path": "/x/mymodule.py",
                "filename": "mymodule.py",
                "document_type": "py",
                "extracted_text": "def foo():\n    return 1",
                "text_length": 22,
                "chunk_type": "function",
                "chunk_name": "foo",
                "signature": "def foo()",
                "line_start": 1,
                "line_end": 2,
                "language": "python",
            },
            {
                "document_id": "mymodule_Bar_5",
                "file_index": 0,
                "path": "/x/mymodule.py",
                "filename": "mymodule.py",
                "document_type": "py",
                "extracted_text": "class Bar:\n    pass",
                "text_length": 18,
                "chunk_type": "class",
                "chunk_name": "Bar",
                "signature": "class Bar",
                "line_start": 5,
                "line_end": 6,
                "language": "python",
            },
        ]
        video_data = {
            "video_id": "mymodule",
            "video_path": "/x/mymodule.py",
            "code_files": segments,
        }

        result = gen.generate_embeddings(video_data, tmp_path)

        # Dispatch reached _process_code_segments and fed every chunk.
        assert result.documents_processed == 2
        assert result.documents_fed == 2
        assert result.errors == []
        assert backend.schema_name == self.CODE_SCHEMA
        assert len(backend.docs) == 2

        # Validate each Document through the production field mapping against
        # the REAL code schema (no Vespa server needed; mismatch -> 400 in prod).
        from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
        from cogniverse_vespa.ingestion_client import VespaPyClient

        schemas_dir = Path(__file__).resolve().parents[3] / "configs" / "schemas"
        client = VespaPyClient(
            {
                "schema_name": self.CODE_SCHEMA,
                "url": "http://localhost",
                "port": 8080,
                "schema_loader": FilesystemSchemaLoader(schemas_dir),
            }
        )
        by_name = {}
        for doc in backend.docs:
            fields = client.process(doc)["fields"]
            by_name[fields["chunk_name"]] = fields

        foo = by_name["foo"]
        assert foo["code_id"] == "mymodule_foo_1"
        assert foo["file_path"] == "/x/mymodule.py"
        assert foo["chunk_type"] == "function"
        assert foo["language"] == "python"
        assert foo["signature"] == "def foo()"
        assert foo["source_code"] == "def foo():\n    return 1"
        assert foo["line_start"] == 1
        assert foo["line_end"] == 2
        assert "embedding" in foo

        bar = by_name["Bar"]
        assert bar["code_id"] == "mymodule_Bar_5"
        assert bar["chunk_type"] == "class"
        assert bar["source_code"] == "class Bar:\n    pass"


class TestVlmDescriptionMapping:
    """VLM frame descriptions must reach the right keyframe documents.

    Regression: video_data["descriptions"] is the VLM wrapper
    {"video_id", "descriptions": {<frame_ref>: text}, ...}; the old code read
    it at the top level and keyed by the segment ENUMERATION index, so every
    keyframe document got description="". The per-frame text lives one level
    down, keyed by the keyframe's frame_number/frame_id.
    """

    def test_frame_description_map_unwraps_vlm_wrapper(self):
        wrapper = {
            "video_id": "v1",
            "descriptions": {"0": "a sunrise", "30": "a city street"},
            "total_descriptions": 2,
        }
        assert EmbeddingGeneratorImpl._frame_description_map(wrapper) == {
            "0": "a sunrise",
            "30": "a city street",
        }

    def test_frame_description_map_handles_empty_and_flat(self):
        assert EmbeddingGeneratorImpl._frame_description_map({}) == {}
        assert EmbeddingGeneratorImpl._frame_description_map(None) == {}
        # Legacy flat {frame_ref: text} map passes through unchanged.
        assert EmbeddingGeneratorImpl._frame_description_map({"0": "x"}) == {"0": "x"}

    def test_segment_frame_ref_prefers_frame_id_then_number(self):
        assert EmbeddingGeneratorImpl._segment_frame_ref({"frame_id": 7}) == "7"
        assert EmbeddingGeneratorImpl._segment_frame_ref({"frame_number": 30}) == "30"
        assert EmbeddingGeneratorImpl._segment_frame_ref({}) is None

    def test_sparse_frames_align_text_to_correct_keyframe(self):
        """Sparse frame_numbers (0, 30, 90) must align each description to its
        own keyframe; an undescribed frame gets ''. The old idx-on-wrapper
        lookup returned '' for every frame."""
        wrapper = {
            "video_id": "v1",
            "descriptions": {"0": "sunrise", "30": "city street"},
            "total_descriptions": 2,
        }
        frame_map = EmbeddingGeneratorImpl._frame_description_map(wrapper)
        segments = [
            {"frame_number": 0},
            {"frame_number": 30},
            {"frame_number": 90},  # no VLM description for this frame
        ]
        resolved = [
            frame_map.get(EmbeddingGeneratorImpl._segment_frame_ref(s), "")
            for s in segments
        ]
        assert resolved == ["sunrise", "city street", ""]

    @patch("cogniverse_core.common.models.get_or_load_model")
    def test_multi_document_feed_is_batched(self, mock_get_model):
        """Segments are fed in batches (one backend call per ~50), not one
        Vespa round-trip per segment."""
        mock_get_model.return_value = (Mock(), None)
        frame_based_config = {
            "schema_name": "test_schema",
            "embedding_model": "test_model",
            "storage_mode": "multi_doc",
            "embedding_type": "multi_vector",
            "model_loader": "colpali",
        }
        mock_logger = Mock()
        backend = Mock()
        calls: list[list] = []

        def _ingest(docs, schema):
            calls.append(list(docs))
            return {"success_count": len(docs)}

        backend.ingest_documents = Mock(side_effect=_ingest)

        gen = EmbeddingGeneratorImpl(frame_based_config, mock_logger, backend)

        segments = [
            {"start_time": i, "end_time": i + 1, "frame_id": i} for i in range(120)
        ]
        with (
            patch.object(
                gen,
                "_generate_segment_embeddings",
                return_value=np.zeros((4, 128), dtype=np.float32),
            ),
            patch.object(
                gen, "_create_segment_document", side_effect=lambda **kw: Mock()
            ),
        ):
            result = gen._process_multi_documents(
                {
                    "video_id": "v",
                    "video_path": "",
                    "transcript": {},
                    "descriptions": {},
                    "source_url": "",
                },
                segments,
            )

        # 120 segments -> 50 + 50 + 20 = 3 batched feeds, not 120.
        assert backend.ingest_documents.call_count == 3
        assert sum(len(c) for c in calls) == 120
        assert result.documents_processed == 120
        assert result.documents_fed == 120


@pytest.mark.unit
@pytest.mark.ci_safe
class TestRemoteFrameBatching:
    """Consecutive frame segments served by a RemoteInferenceClient must be
    encoded in batched process_images calls, preserving segment order and
    per-segment error containment."""

    @pytest.fixture
    def frame_config(self):
        return {
            "schema_name": "test_schema",
            "embedding_model": "test_model",
            "storage_mode": "multi_doc",
            "embedding_type": "multi_vector",
            "model_loader": "colpali",
        }

    def _generator_with_remote(self, frame_config, calls):
        """Build a generator whose processor is a real RemoteInferenceClient
        with process_images stubbed to record batch sizes."""
        from cogniverse_core.common.models.model_loaders import (
            RemoteInferenceClient,
        )

        generator = EmbeddingGeneratorImpl(frame_config, Mock(), Mock())
        client = RemoteInferenceClient(endpoint_url="http://unused:1")

        def fake_process_images(images, **kwargs):
            calls.append(len(images))
            per_image = [
                np.full((4, 16), fill_value=len(calls) * 100 + i, dtype=np.float32)
                for i in range(len(images))
            ]
            embeddings = (
                per_image[0]
                if len(per_image) == 1
                else np.array(per_image, dtype=object)
            )
            return {"embeddings": embeddings}

        client.process_images = fake_process_images
        generator.model = client
        generator.processor = client
        return generator

    def _frame_segments(self, tmp_path, count):
        from PIL import Image as PILImage

        segments = []
        for i in range(count):
            p = tmp_path / f"frame_{i}.png"
            PILImage.new("RGB", (2, 2), color=(i, 0, 0)).save(p)
            segments.append({"frame_path": str(p), "frame_id": i})
        return segments

    def test_consecutive_frames_share_one_remote_call(self, frame_config, tmp_path):
        calls: list[int] = []
        generator = self._generator_with_remote(frame_config, calls)
        segments = self._frame_segments(tmp_path, 8)

        results = list(
            generator._iter_segment_embeddings(
                segments, Path("v.mp4"), {"video_id": "v"}
            )
        )

        assert calls == [8], f"expected one batched call, got batches {calls}"
        assert [idx for idx, _, _ in results] == list(range(8))
        for i, (_, seg, emb) in enumerate(results):
            assert seg["frame_id"] == i
            assert isinstance(emb, np.ndarray)
            assert emb.shape == (4, 16)
            assert emb.dtype == np.float32
            # Row i of the single batch carries value 100 + i.
            assert float(emb[0, 0]) == 100.0 + i

    def test_mixed_segments_batch_only_frame_runs(self, frame_config, tmp_path):
        calls: list[int] = []
        generator = self._generator_with_remote(frame_config, calls)
        frames = self._frame_segments(tmp_path, 3)
        time_seg = {"start_time": 0.0, "end_time": 5.0}
        segments = [frames[0], frames[1], time_seg, frames[2]]

        sentinel = np.ones((2, 16), dtype=np.float32)
        generator._generate_segment_embeddings = Mock(return_value=sentinel)

        results = list(
            generator._iter_segment_embeddings(
                segments, Path("v.mp4"), {"video_id": "v"}
            )
        )

        # Two frame runs → two remote calls of sizes 2 and 1; the time
        # segment goes through the single-segment path in position.
        assert calls == [2, 1]
        assert [idx for idx, _, _ in results] == [0, 1, 2, 3]
        assert results[2][2] is sentinel
        generator._generate_segment_embeddings.assert_called_once_with(
            time_seg, Path("v.mp4"), {"video_id": "v"}, "v_seg_2"
        )

    def test_failed_batch_falls_back_to_single_frames(self, frame_config, tmp_path):
        calls: list[int] = []
        generator = self._generator_with_remote(frame_config, calls)
        segments = self._frame_segments(tmp_path, 3)

        original = generator.processor.process_images

        def flaky_process_images(images, **kwargs):
            if len(images) > 1:
                calls.append(len(images))
                raise ConnectionError("batch endpoint hiccup")
            return original(images, **kwargs)

        generator.processor.process_images = flaky_process_images

        results = list(
            generator._iter_segment_embeddings(
                segments, Path("v.mp4"), {"video_id": "v"}
            )
        )

        # One failed batch of 3, then three single-frame retries.
        assert calls == [3, 1, 1, 1]
        assert [idx for idx, _, _ in results] == [0, 1, 2]
        for _, _, emb in results:
            assert isinstance(emb, np.ndarray)
            assert emb.shape == (4, 16)


def _write_short_mp4(path, n_frames: int = 30, size: int = 64) -> None:
    import cv2

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 30.0, (size, size))
    try:
        for _ in range(n_frames):
            writer.write(np.zeros((size, size, 3), dtype=np.uint8))
    finally:
        writer.release()


@pytest.mark.unit
class TestThreadLocalCapture:
    """The cv2 capture cache must be per-thread so a concurrent video thread
    opening a different file cannot release another thread's live handle."""

    def test_capture_survives_peer_thread_opening_other_video(self, tmp_path):
        import threading

        p1 = tmp_path / "v1.mp4"
        p2 = tmp_path / "v2.mp4"
        _write_short_mp4(p1)
        _write_short_mp4(p2)

        gen = EmbeddingGeneratorImpl(
            {
                "schema_name": "s",
                "embedding_model": "m",
                "model_loader": "colqwen",  # lazy: no model load at init
            },
            Mock(),
        )

        holder = {}
        a_opened = threading.Event()
        b_done = threading.Event()

        def thread_a():
            holder["cap_a"] = gen._get_video_capture(p1)
            a_opened.set()
            assert b_done.wait(timeout=5)
            holder["cap_a2"] = gen._get_video_capture(p1)

        t = threading.Thread(target=thread_a)
        t.start()
        assert a_opened.wait(timeout=5)

        # Main thread opens a DIFFERENT video. On the old shared-attribute code
        # this released thread A's capture; with thread-local storage it does not.
        gen._get_video_capture(p2)
        b_done.set()
        t.join(timeout=5)

        cap_a = holder["cap_a"]
        try:
            assert cap_a.isOpened() is True
            # A's cached handle is intact and re-returned (still its own thread's).
            assert holder["cap_a2"] is cap_a
        finally:
            cap_a.release()
            gen._release_video_capture()


class TestFeedRejectionSurfacing:
    """The backend names rejected docs in failed_documents; dropping them
    reported a partial feed as fully successful."""

    def _impl(self):
        impl = object.__new__(EmbeddingGeneratorImpl)
        impl.schema_name = "video_test"
        impl.logger = Mock()
        client = Mock()
        client.ingest_documents.return_value = {
            "success_count": 2,
            "failed_count": 1,
            "failed_documents": [{"id": "doc-bad", "error": "HTTP 400"}],
            "total_documents": 3,
        }
        impl.backend_client = client
        return impl

    def test_feed_documents_records_rejections_into_errors(self):
        impl = self._impl()
        errors: list = []

        fed = impl._feed_documents([Mock()] * 3, errors=errors)

        assert fed == 2
        assert errors == [
            {"segment_id": "doc-bad", "error_type": "FeedRejected", "error": "HTTP 400"}
        ]

    def test_feed_documents_without_errors_list_still_returns_count(self):
        impl = self._impl()
        assert impl._feed_documents([Mock()] * 3) == 2

    def test_feed_documents_clean_batch_records_nothing(self):
        impl = self._impl()
        impl.backend_client.ingest_documents.return_value = {
            "success_count": 3,
            "failed_count": 0,
            "failed_documents": [],
            "total_documents": 3,
        }
        errors: list = []
        assert impl._feed_documents([Mock()] * 3, errors=errors) == 3
        assert errors == []


@contextmanager
def _colpali_pooling_server(fail):
    """A vLLM ColPali ``/pooling`` endpoint. ``fail(n)`` decides whether the
    n-th request (from 1) gets a 503; every other request gets a 4-token
    vector. Yields the URL and the request count."""
    from cogniverse_foundation.inference_specs import get_inference_service_spec

    dim = get_inference_service_spec("vllm_colpali").output_dimension
    seen = [0]
    lock = threading.Lock()

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            with lock:
                seen[0] += 1
                number = seen[0]
            if fail(number):
                status, body = 503, json.dumps({"error": "colpali overloaded"})
            else:
                values = np.arange(4 * dim, dtype=np.float32) / (4 * dim)
                encoded = base64.b64encode(values.tobytes()).decode()
                status, body = 200, json.dumps({"data": [{"data": encoded}]})
            raw = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


# The ColPali service's video-chunk schema.
(_COLQWEN_CHUNK_SCHEMA,) = {s for s in COLPALI_SCHEMAS if "chunk" in s}


def _colqwen_generator(url: str, backend) -> EmbeddingGeneratorImpl:
    return EmbeddingGeneratorImpl(
        {
            "schema_name": _COLQWEN_CHUNK_SCHEMA,
            "embedding_model": "TomoroAI/tomoro-colqwen3-embed-4b",
            "embedding_type": "multi_vector",
            "model_loader": "colqwen",
            "storage_mode": "multi_doc",
            "remote_inference_url": url,
        },
        Mock(),
        backend,
    )


class _RecordingBackend:
    def __init__(self):
        self.fed: list = []

    def ingest_documents(self, documents, schema_name):
        self.fed.extend(documents)
        return {"success_count": len(documents), "failed_documents": []}


def _one_second_chunk(tmp_path: Path) -> Path:
    chunk = tmp_path / "chunk.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(_SAMPLE_VIDEO), "-t", "1", str(chunk)],
        check=True,
        capture_output=True,
    )
    return chunk


@pytest.mark.colpali
@pytest.mark.requires_ffmpeg
class TestColPaliSegmentAttempts:
    """A ColPali-served segment is attempted at most twice; frame batches
    keep the client's own retry."""

    def test_a_chunk_that_always_fails_is_called_exactly_twice(self, tmp_path):
        chunk = _one_second_chunk(tmp_path)
        backend = _RecordingBackend()
        with _colpali_pooling_server(lambda n: True) as (url, seen):
            result = _colqwen_generator(url, backend).generate_embeddings(
                {
                    "video_id": "clip",
                    "video_path": str(chunk),
                    "chunks": [{"chunk_path": str(chunk)}],
                },
                tmp_path,
            )

        # One sampled frame per attempt, two attempts.
        assert seen == [2]
        assert backend.fed == []
        assert [(e["segment_id"], e["error_type"]) for e in result.errors] == [
            ("clip_seg_0", "HTTPError")
        ]

    def test_a_time_segment_that_always_fails_is_called_exactly_twice(self, tmp_path):
        backend = _RecordingBackend()
        with _colpali_pooling_server(lambda n: True) as (url, seen):
            result = _colqwen_generator(url, backend).generate_embeddings(
                {
                    "video_id": "clip",
                    "video_path": str(_SAMPLE_VIDEO),
                    "segments": [{"start_time": 0.0, "end_time": 1.0}],
                },
                tmp_path,
            )

        assert seen == [2]
        assert backend.fed == []
        assert [(e["segment_id"], e["error_type"]) for e in result.errors] == [
            ("clip_seg_0", "HTTPError")
        ]

    def test_a_frame_batch_keeps_the_client_retry(self, tmp_path):
        from PIL import Image as PILImage

        frames = []
        for index in range(3):
            path = tmp_path / f"frame_{index}.png"
            PILImage.new("RGB", (4, 4), color=(index, 0, 0)).save(path)
            frames.append({"frame_path": str(path), "frame_id": index})
        backend = _RecordingBackend()
        # The 503 goes to the last of the first attempt's three requests: an
        # earlier one would cancel frames not yet posted.
        with _colpali_pooling_server(lambda n: n == 3) as (url, seen):
            result = _colqwen_generator(url, backend).generate_embeddings(
                {"video_id": "clip", "video_path": "clip.mp4", "keyframes": frames},
                tmp_path,
            )

        # The batch's first attempt posts all three frames, one of which gets
        # the 503; the client's retry posts all three again.
        assert seen == [6]
        assert result.errors == []
        assert [doc.id for doc in backend.fed] == [
            "clip_seg_0",
            "clip_seg_1",
            "clip_seg_2",
        ]
