"""
Unit tests for SearchAgent
"""

import asyncio
from unittest.mock import AsyncMock, Mock, patch

import dspy
import numpy as np
import pytest

from cogniverse_agents.search_agent import (
    ContentProcessor,
    EncoderCapabilityError,
    EnsembleOutcome,
    SearchAgent,
    SearchAgentDeps,
    SearchInput,
)
from cogniverse_core.query.encoders import (
    EncoderNotConfiguredError,
    SharedQueryEncoder,
)


def _memory_config_manager():
    """The injected ConfigManager every agent constructor requires."""
    from cogniverse_foundation.config.manager import ConfigManager
    from tests.utils.memory_store import InMemoryConfigStore

    store = InMemoryConfigStore()
    store.initialize()
    return ConfigManager(store=store)


# Create a mock schema_loader for all tests
mock_schema_loader = Mock()


@pytest.mark.unit
class TestContentProcessor:
    """Test cases for ContentProcessor class"""

    @pytest.fixture
    def mock_query_encoder(self):
        """Mock query encoder"""
        encoder = Mock()
        encoder.encode_video = Mock(return_value=np.random.rand(128))
        encoder.encode_image = Mock(return_value=np.random.rand(128))
        encoder.encode_frames = Mock(return_value=np.random.rand(128))
        return encoder

    @pytest.fixture
    def video_processor(self, mock_query_encoder):
        """Video processor with mocked encoder"""
        return ContentProcessor(mock_query_encoder)

    @pytest.mark.ci_fast
    def test_process_video_file_with_encode_video(self, video_processor):
        """Test video file processing when encoder has encode_video method"""
        video_data = b"fake_video_data"
        filename = "test_video.mp4"

        # Mock the encoder to have encode_video method
        video_processor.query_encoder.encode_video.return_value = np.random.rand(128)

        embeddings = video_processor.process_video_file(video_data, filename)

        assert isinstance(embeddings, np.ndarray)
        assert embeddings.shape == (128,)
        video_processor.query_encoder.encode_video.assert_called_once()

    def test_process_image_file_with_encode_image(self, video_processor):
        """Test image file processing when encoder has encode_image method"""
        image_data = b"fake_image_data"
        filename = "test_image.jpg"

        # Mock the encoder to have encode_image method
        video_processor.query_encoder.encode_image.return_value = np.random.rand(128)

        embeddings = video_processor.process_image_file(image_data, filename)

        assert isinstance(embeddings, np.ndarray)
        assert embeddings.shape == (128,)
        video_processor.query_encoder.encode_image.assert_called_once()

    def test_process_video_file_without_video_support(self, mock_query_encoder):
        """Test video processing when encoder doesn't support video"""
        # Remove video encoding methods
        del mock_query_encoder.encode_video
        del mock_query_encoder.encode_frames

        processor = ContentProcessor(mock_query_encoder)

        with pytest.raises(
            EncoderCapabilityError, match="does not support video encoding"
        ):
            processor.process_video_file(b"fake_data", "test.mp4")

    def test_process_image_file_without_image_support(self, mock_query_encoder):
        """Test image processing when encoder doesn't support images"""
        # Remove image encoding methods
        del mock_query_encoder.encode_image

        processor = ContentProcessor(mock_query_encoder)

        with pytest.raises(
            EncoderCapabilityError, match="does not support image encoding"
        ):
            processor.process_image_file(b"fake_data", "test.jpg")

    def test_process_video_file_cleanup(self, video_processor):
        """Test that temporary files are cleaned up after processing"""
        video_data = b"fake_video_data"
        filename = "test_video.mp4"

        # Mock the encoder to have encode_video method
        video_processor.query_encoder.encode_video.return_value = np.random.rand(128)

        # Track temp file creation and cleanup
        temp_files_before = list(video_processor.temp_dir.glob("*"))

        embeddings = video_processor.process_video_file(video_data, filename)

        temp_files_after = list(video_processor.temp_dir.glob("*"))

        # Verify embeddings returned and temp files cleaned up
        assert isinstance(embeddings, np.ndarray)
        assert len(temp_files_after) == len(temp_files_before)  # No new temp files left


@pytest.mark.unit
class TestSearchAgent:
    """Test cases for SearchAgent class"""

    @pytest.fixture
    def mock_config(self):
        """Mock configuration"""
        return {
            "active_video_profile": "video_embeddinggemma2_sv_chunk_30s",
            "video_processing_profiles": {
                "video_embeddinggemma2_sv_chunk_30s": {
                    "embedding_model": "google/embeddinggemma-2",
                    "embedding_type": "single_vector",
                }
            },
        }

    @pytest.fixture
    def mock_vespa_client(self):
        """Mock search backend (Vespa)"""
        client = Mock()
        # Create mock search results with proper structure
        result1 = Mock()
        result1.document.id = "video1"
        result1.document.metadata = {"video_id": "video1", "frame_id": "frame1"}
        result1.score = 0.95

        result2 = Mock()
        result2.document.id = "video2"
        result2.document.metadata = {"video_id": "video2", "frame_id": "frame2"}
        result2.score = 0.87

        client.search.return_value = [result1, result2]
        return client

    @pytest.fixture
    def mock_query_encoder(self):
        """Mock query encoder"""
        encoder = Mock()
        encoder.encode.return_value = np.random.rand(128)
        encoder.encode_video = Mock(return_value=np.random.rand(128))
        encoder.encode_image = Mock(return_value=np.random.rand(128))
        return encoder

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    @pytest.mark.ci_fast
    def test_enhanced_agent_initialization(
        self,
        mock_get_config,
        mock_registry,
        mock_encoder_factory,
        mock_config,
        mock_vespa_client,
        mock_query_encoder,
    ):
        """Test SearchAgent initialization"""
        # Mock backend registry
        mock_search_backend = Mock()
        mock_registry.return_value.get_search_backend.return_value = mock_search_backend

        mock_get_config.return_value = mock_config
        mock_encoder_factory.create_encoder.return_value = mock_query_encoder

        agent = SearchAgent(
            deps=SearchAgentDeps(
                backend_url="http://localhost",
                backend_port=8080,
            ),
            schema_loader=mock_schema_loader,
            config_manager=_memory_config_manager(),
        )

        # Verify agent initialized with correct dependencies
        assert agent.config is not None
        # Construction resolves nothing: the backend comes from the registry
        # per search, so the agent holds no instance to go stale.
        assert mock_registry.return_value.get_search_backend.call_args_list == []
        assert hasattr(agent, "_shared_backend") is False
        assert agent._backend_type is not None
        assert agent._backend_config is not None
        assert agent.query_encoder == mock_query_encoder
        assert agent.embedding_type == "multi_vector"
        assert isinstance(agent.content_processor, ContentProcessor)

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    @pytest.mark.ci_fast
    def test_search_by_text(
        self,
        mock_get_config,
        mock_registry,
        mock_encoder_factory,
        mock_config,
        mock_vespa_client,
        mock_query_encoder,
    ):
        """Test text-based video search"""
        # Mock backend registry
        mock_search_backend = mock_vespa_client
        mock_registry.return_value.get_search_backend.return_value = mock_search_backend

        mock_get_config.return_value = mock_config
        mock_encoder_factory.create_encoder.return_value = mock_query_encoder

        agent = SearchAgent(
            deps=SearchAgentDeps(
                backend_url="http://localhost",
                backend_port=8080,
            ),
            schema_loader=mock_schema_loader,
            config_manager=_memory_config_manager(),
        )

        results = agent._search_by_text(
            "find cats", tenant_id="test_tenant", top_k=5, ranking="binary_binary"
        )

        # Each result is the real flatten-and-merge of a backend SearchResult:
        # {"id": sr.document.id, "score": sr.score, **sr.document.metadata}.
        # id + score come from attributes OUTSIDE metadata, so asserting them
        # proves the transformation rather than echoing the mock's metadata.
        assert len(results) == 2
        assert results[0] == {
            "id": "video1",
            "score": 0.95,
            "video_id": "video1",
            "frame_id": "frame1",
        }
        assert results[1] == {
            "id": "video2",
            "score": 0.87,
            "video_id": "video2",
            "frame_id": "frame2",
        }
        # The agent neither builds nor calls the encoder: it hands the backend
        # a SharedQueryEncoder, which encodes only if the strategy asks.
        [query_dict] = [c.args[0] for c in mock_search_backend.search.call_args_list]
        assert "query_embeddings" not in query_dict
        assert isinstance(query_dict["query_encoder"], SharedQueryEncoder)
        assert mock_encoder_factory.create_encoder.call_count == 0
        assert mock_query_encoder.encode.call_count == 0
        # A strategy that reads embeddings builds the encoder once and encodes.
        encoded = query_dict["query_encoder"].encode("find cats")
        assert encoded is mock_query_encoder.encode.return_value
        mock_query_encoder.encode.assert_called_once_with("find cats")
        assert mock_encoder_factory.create_encoder.call_count == 1

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    @pytest.mark.ci_fast
    def test_search_by_video(
        self,
        mock_get_config,
        mock_registry,
        mock_encoder_factory,
        mock_config,
        mock_vespa_client,
        mock_query_encoder,
    ):
        """Test video-based video search"""
        # Mock backend registry
        mock_search_backend = mock_vespa_client
        mock_registry.return_value.get_search_backend.return_value = mock_search_backend

        mock_get_config.return_value = mock_config
        mock_encoder_factory.create_encoder.return_value = mock_query_encoder

        agent = SearchAgent(
            deps=SearchAgentDeps(
                backend_url="http://localhost",
                backend_port=8080,
            ),
            schema_loader=mock_schema_loader,
            config_manager=_memory_config_manager(),
        )

        # Mock video processor
        agent.content_processor.process_video_file = Mock(
            return_value=np.random.rand(128)
        )

        video_data = b"fake_video_data"
        results = agent._search_by_video(
            video_data,
            "test.mp4",
            tenant_id="test_tenant",
            top_k=5,
            ranking="binary_binary",
        )

        assert len(results) == 2
        assert results[0] == {
            "id": "video1",
            "score": 0.95,
            "video_id": "video1",
            "frame_id": "frame1",
        }
        assert results[1] == {
            "id": "video2",
            "score": 0.87,
            "video_id": "video2",
            "frame_id": "frame2",
        }
        agent.content_processor.process_video_file.assert_called_once_with(
            video_data, "test.mp4"
        )
        mock_search_backend.search.assert_called_once()

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    def test_search_by_image(
        self,
        mock_get_config,
        mock_registry,
        mock_encoder_factory,
        mock_config,
        mock_vespa_client,
        mock_query_encoder,
    ):
        """Test image-based video search"""
        # Mock backend registry
        mock_search_backend = mock_vespa_client
        mock_registry.return_value.get_search_backend.return_value = mock_search_backend

        mock_get_config.return_value = mock_config
        mock_encoder_factory.create_encoder.return_value = mock_query_encoder

        agent = SearchAgent(
            deps=SearchAgentDeps(
                backend_url="http://localhost",
                backend_port=8080,
            ),
            schema_loader=mock_schema_loader,
            config_manager=_memory_config_manager(),
        )

        # Mock video processor
        agent.content_processor.process_image_file = Mock(
            return_value=np.random.rand(128)
        )

        image_data = b"fake_image_data"
        results = agent._search_by_image(
            image_data,
            "test.jpg",
            tenant_id="test_tenant",
            top_k=5,
            ranking="binary_binary",
        )

        assert len(results) == 2
        assert results[0] == {
            "id": "video1",
            "score": 0.95,
            "video_id": "video1",
            "frame_id": "frame1",
        }
        assert results[1] == {
            "id": "video2",
            "score": 0.87,
            "video_id": "video2",
            "frame_id": "frame2",
        }
        agent.content_processor.process_image_file.assert_called_once_with(
            image_data, "test.jpg"
        )
        mock_search_backend.search.assert_called_once()

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    def test_process_enhanced_task_with_text(
        self,
        mock_get_config,
        mock_registry,
        mock_encoder_factory,
        mock_config,
        mock_vespa_client,
        mock_query_encoder,
    ):
        """Test processing enhanced task with text query"""
        # Mock backend registry
        mock_search_backend = mock_vespa_client
        mock_registry.return_value.get_search_backend.return_value = mock_search_backend

        mock_get_config.return_value = mock_config
        mock_encoder_factory.create_encoder.return_value = mock_query_encoder

        agent = SearchAgent(
            deps=SearchAgentDeps(
                backend_url="http://localhost",
                backend_port=8080,
            ),
            schema_loader=mock_schema_loader,
            config_manager=_memory_config_manager(),
        )

        # Create task dict with text data part
        task = {
            "id": "test_task",
            "tenant_id": "test_tenant",
            "messages": [
                {
                    "role": "user",
                    "parts": [
                        {"kind": "data", "data": {"query": "find dogs", "top_k": 5}}
                    ],
                }
            ],
        }

        result = agent.process_enhanced_task(task)

        assert result["task_id"] == "test_task"
        assert result["status"] == "completed"
        assert result["search_type"] == "text"
        assert len(result["results"]) == 2
        assert result["total_results"] == 2

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    def test_process_enhanced_task_with_video(
        self,
        mock_get_config,
        mock_registry,
        mock_encoder_factory,
        mock_config,
        mock_vespa_client,
        mock_query_encoder,
    ):
        """Test processing enhanced task with video query"""
        # Mock backend registry
        mock_search_backend = mock_vespa_client
        mock_registry.return_value.get_search_backend.return_value = mock_search_backend

        mock_get_config.return_value = mock_config
        mock_encoder_factory.create_encoder.return_value = mock_query_encoder

        agent = SearchAgent(
            deps=SearchAgentDeps(
                backend_url="http://localhost",
                backend_port=8080,
            ),
            schema_loader=mock_schema_loader,
            config_manager=_memory_config_manager(),
        )

        # Mock video processor
        agent.content_processor.process_video_file = Mock(
            return_value=np.random.rand(128)
        )

        # Create task dict with video part
        task = {
            "id": "test_task",
            "tenant_id": "test_tenant",
            "messages": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "kind": "video",
                            "video_data": b"fake_video",
                            "filename": "test.mp4",
                        }
                    ],
                }
            ],
        }

        result = agent.process_enhanced_task(task)

        assert result["task_id"] == "test_task"
        assert result["status"] == "completed"
        assert result["search_type"] == "video"
        assert len(result["results"]) == 2
        assert result["total_results"] == 2

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    def test_process_enhanced_task_with_image(
        self,
        mock_get_config,
        mock_registry,
        mock_encoder_factory,
        mock_config,
        mock_vespa_client,
        mock_query_encoder,
    ):
        """Test processing enhanced task with image query"""
        # Mock backend registry
        mock_search_backend = mock_vespa_client
        mock_registry.return_value.get_search_backend.return_value = mock_search_backend

        mock_get_config.return_value = mock_config
        mock_encoder_factory.create_encoder.return_value = mock_query_encoder

        agent = SearchAgent(
            deps=SearchAgentDeps(
                backend_url="http://localhost",
                backend_port=8080,
            ),
            schema_loader=mock_schema_loader,
            config_manager=_memory_config_manager(),
        )

        # Mock video processor
        agent.content_processor.process_image_file = Mock(
            return_value=np.random.rand(128)
        )

        # Create task dict with image part
        task = {
            "id": "test_task",
            "tenant_id": "test_tenant",
            "messages": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "kind": "image",
                            "image_data": b"fake_image",
                            "filename": "test.jpg",
                        }
                    ],
                }
            ],
        }

        result = agent.process_enhanced_task(task)

        assert result["task_id"] == "test_task"
        assert result["status"] == "completed"
        assert result["search_type"] == "image"
        assert len(result["results"]) == 2
        assert result["total_results"] == 2

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    def test_process_enhanced_task_with_mixed_parts(
        self,
        mock_get_config,
        mock_registry,
        mock_encoder_factory,
        mock_config,
        mock_vespa_client,
        mock_query_encoder,
    ):
        """Test processing enhanced task with multiple query types"""
        # Mock backend registry
        mock_search_backend = mock_vespa_client
        mock_registry.return_value.get_search_backend.return_value = mock_search_backend

        mock_get_config.return_value = mock_config
        mock_encoder_factory.create_encoder.return_value = mock_query_encoder

        agent = SearchAgent(
            deps=SearchAgentDeps(
                backend_url="http://localhost",
                backend_port=8080,
            ),
            schema_loader=mock_schema_loader,
            config_manager=_memory_config_manager(),
        )

        # Mock video processor
        agent.content_processor.process_video_file = Mock(
            return_value=np.random.rand(128)
        )
        agent.content_processor.process_image_file = Mock(
            return_value=np.random.rand(128)
        )

        # Create task dict with multiple parts
        task = {
            "id": "test_task",
            "tenant_id": "test_tenant",
            "messages": [
                {
                    "role": "user",
                    "parts": [
                        {"kind": "data", "data": {"query": "find cats", "top_k": 3}},
                        {
                            "kind": "video",
                            "video_data": b"fake_video",
                            "filename": "test.mp4",
                        },
                        {
                            "kind": "image",
                            "image_data": b"fake_image",
                            "filename": "test.jpg",
                        },
                    ],
                }
            ],
        }

        result = agent.process_enhanced_task(task)

        assert result["task_id"] == "test_task"
        assert result["status"] == "completed"
        # Should have results from all three searches (2 each = 6 total)
        assert result["total_results"] == 6

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    def test_process_enhanced_task_empty_messages(
        self,
        mock_get_config,
        mock_registry,
        mock_encoder_factory,
        mock_config,
        mock_vespa_client,
        mock_query_encoder,
    ):
        """Test processing task with no messages"""
        # Mock backend registry
        mock_search_backend = Mock()
        mock_registry.return_value.get_search_backend.return_value = mock_search_backend

        mock_get_config.return_value = mock_config
        mock_encoder_factory.create_encoder.return_value = mock_query_encoder

        agent = SearchAgent(
            deps=SearchAgentDeps(
                backend_url="http://localhost",
                backend_port=8080,
            ),
            schema_loader=mock_schema_loader,
            config_manager=_memory_config_manager(),
        )

        task = {"id": "test_task", "messages": []}

        with pytest.raises(ValueError, match="Task contains no messages"):
            agent.process_enhanced_task(task)

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    def test_process_enhanced_task_no_valid_parts(
        self,
        mock_get_config,
        mock_registry,
        mock_encoder_factory,
        mock_config,
        mock_vespa_client,
        mock_query_encoder,
    ):
        """Test processing task with no valid search parts"""
        # Mock backend registry
        mock_search_backend = Mock()
        mock_registry.return_value.get_search_backend.return_value = mock_search_backend

        mock_get_config.return_value = mock_config
        mock_encoder_factory.create_encoder.return_value = mock_query_encoder

        agent = SearchAgent(
            deps=SearchAgentDeps(
                backend_url="http://localhost",
                backend_port=8080,
            ),
            schema_loader=mock_schema_loader,
            config_manager=_memory_config_manager(),
        )

        # Create task with data part but no query field
        task = {
            "id": "test_task",
            "tenant_id": "test_tenant",
            "messages": [
                {
                    "role": "user",
                    "parts": [{"kind": "data", "data": {"no_query": "invalid"}}],
                }
            ],
        }

        result = agent.process_enhanced_task(task)

        assert result["task_id"] == "test_task"
        assert result["status"] == "completed"
        assert result["total_results"] == 0
        assert len(result["results"]) == 0


@pytest.mark.unit
class TestSearchAgentEdgeCases:
    """Test edge cases and error conditions for SearchAgent"""

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    def test_vespa_client_initialization_failure(
        self, mock_get_config, mock_registry, mock_encoder_factory
    ):
        """Test handling of Vespa client initialization failure on first use"""
        mock_config = Mock()
        mock_config.get_active_profile.return_value = "frame_based_colpali"
        mock_config.get.return_value = {}
        mock_get_config.return_value = mock_config
        mock_encoder_factory.create_encoder.return_value = Mock()

        # Backend creation succeeds at init (lazy, no backend created)
        mock_registry.return_value.get_search_backend.return_value = Mock()

        agent = SearchAgent(
            deps=SearchAgentDeps(
                profile="frame_based_colpali",
                backend_url="http://localhost",
                backend_port=8080,
            ),
            schema_loader=mock_schema_loader,
            config_manager=_memory_config_manager(),
        )

        # Now make the registry fail for the next backend creation
        mock_registry.return_value.get_search_backend.side_effect = Exception(
            "Vespa connection failed"
        )

        with pytest.raises(Exception, match="Vespa connection failed"):
            agent._get_backend()

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    def test_query_encoder_initialization_failure(
        self, mock_get_config, mock_registry, mock_encoder_factory
    ):
        """Test handling of query encoder initialization failure"""
        # Mock backend registry
        mock_search_backend = Mock()
        mock_registry.return_value.get_search_backend.return_value = mock_search_backend

        mock_config = Mock()
        mock_config.get_active_profile.return_value = "frame_based_colpali"
        mock_config.get.return_value = {}  # Return empty dict instead of Mock
        mock_get_config.return_value = mock_config
        mock_encoder_factory.create_encoder.side_effect = Exception(
            "Encoder creation failed"
        )

        # Construction needs no encoder; its first use raises the typed fault.
        agent = SearchAgent(
            deps=SearchAgentDeps(
                profile="frame_based_colpali",
                tenant_id="test_tenant",
                backend_url="http://localhost",
                backend_port=8080,
            ),
            schema_loader=mock_schema_loader,
            config_manager=_memory_config_manager(),
        )
        assert mock_encoder_factory.create_encoder.call_count == 0
        with pytest.raises(EncoderNotConfiguredError) as failure:
            agent.query_encoder
        assert str(failure.value) == (
            "Profile 'frame_based_colpali' declares a query encoder that could not "
            "be built: Exception: Encoder creation failed"
        )
        assert failure.value.profile == "frame_based_colpali"

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    def test_search_failure_handling(
        self, mock_get_config, mock_registry, mock_encoder_factory
    ):
        """Test handling of search failures"""
        mock_config = Mock()
        mock_config.get_active_profile.return_value = "frame_based_colpali"
        mock_config.get.return_value = {}

        mock_get_config.return_value = mock_config
        mock_search_backend = Mock()
        mock_search_backend.search.side_effect = Exception("Search failed")
        mock_registry.return_value.get_search_backend.return_value = mock_search_backend
        mock_encoder_factory.create_encoder.return_value = Mock()

        agent = SearchAgent(
            deps=SearchAgentDeps(
                profile="frame_based_colpali",
                backend_url="http://localhost",
                backend_port=8080,
            ),
            schema_loader=mock_schema_loader,
            config_manager=_memory_config_manager(),
        )

        with pytest.raises(Exception, match="Search failed"):
            agent._search_by_text(
                "test query", tenant_id="test_tenant", ranking="binary_binary"
            )

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    def test_search_by_text_omits_strategy_when_no_ranking(
        self, mock_get_config, mock_registry, mock_encoder_factory
    ):
        """With no explicit ranking, the agent must send strategy=None so the
        backend auto-selects the schema default — not a hardcoded binary_binary
        (invalid for audio)."""
        mock_config = Mock()
        mock_config.get_active_profile.return_value = "frame_based_colpali"
        mock_config.get.return_value = {}
        mock_get_config.return_value = mock_config

        mock_search_backend = Mock()
        mock_search_backend.search.return_value = []
        mock_registry.return_value.get_search_backend.return_value = mock_search_backend
        mock_encoder = Mock()
        mock_encoder.encode.return_value = [[0.0] * 128]
        mock_encoder_factory.create_encoder.return_value = mock_encoder

        agent = SearchAgent(
            deps=SearchAgentDeps(
                profile="frame_based_colpali",
                backend_url="http://localhost",
                backend_port=8080,
            ),
            schema_loader=mock_schema_loader,
            config_manager=_memory_config_manager(),
        )

        agent._search_by_text("test query", tenant_id="test_tenant")

        query_dict = mock_search_backend.search.call_args[0][0]
        assert query_dict["strategy"] is None
        assert query_dict["strategy"] != "binary_binary"


@pytest.mark.unit
class TestSearchAgentAdvancedFeatures:
    """Test advanced features and edge cases"""

    @pytest.fixture
    def configured_agent(self):
        """Agent configured for advanced testing"""
        mock_config = {
            "active_video_profile": "video_embeddinggemma2_sv_chunk_30s",
            "video_processing_profiles": {
                "video_embeddinggemma2_sv_chunk_30s": {
                    "embedding_model": "google/embeddinggemma-2",
                    "embedding_type": "single_vector",
                }
            },
        }

        with (
            patch("cogniverse_foundation.config.utils.get_config") as mock_get_config,
            patch(
                "cogniverse_agents.search_agent.get_backend_registry"
            ) as mock_registry,
            patch(
                "cogniverse_core.query.encoders.QueryEncoderFactory"
            ) as mock_encoder_factory,
        ):
            mock_get_config.return_value = mock_config
            mock_search_backend = Mock()
            mock_search_backend.search.return_value = []  # Empty results for some tests
            mock_registry.return_value.get_search_backend.return_value = (
                mock_search_backend
            )

            mock_query_encoder = Mock()
            mock_query_encoder.encode.return_value = np.random.rand(128)
            mock_encoder_factory.create_encoder.return_value = mock_query_encoder

            agent = SearchAgent(
                deps=SearchAgentDeps(
                    tenant_id="test_tenant",
                    backend_url="http://localhost",
                    backend_port=8080,
                ),
                schema_loader=mock_schema_loader,
                config_manager=_memory_config_manager(),
            )
            agent._get_backend = lambda: mock_search_backend
            # The encoder is built on first use, after this patch has exited.
            agent.query_encoder = mock_query_encoder
            return agent

    @pytest.mark.ci_fast
    def test_search_with_empty_results(self, configured_agent):
        """Test handling of empty search results"""
        # Vespa client is already configured to return empty results
        results = configured_agent._search_by_text(
            "non-existent content",
            tenant_id="test_tenant",
            top_k=5,
            ranking="binary_binary",
        )

        assert isinstance(results, list)
        assert len(results) == 0

    @pytest.mark.ci_fast
    def test_search_with_different_rankings(self, configured_agent):
        """Test search with different ranking strategies"""
        # Test with float_binary ranking
        results = configured_agent._search_by_text(
            "find cats", tenant_id="test_tenant", top_k=5, ranking="float_binary"
        )
        assert isinstance(results, list)

        # Test with default ranking (when not specified)
        results = configured_agent._search_by_text(
            "find cats", tenant_id="test_tenant", top_k=5
        )
        assert isinstance(results, list)

    def test_search_with_temporal_parameters(self, configured_agent):
        """Test search with date range filters (currently logs warning as not yet supported)"""
        results = configured_agent._search_by_text(
            "find recent videos",
            tenant_id="test_tenant",
            top_k=5,
            ranking="binary_binary",
            start_date="2024-01-01",
            end_date="2024-01-31",
        )

        assert isinstance(results, list)
        # Search backend should be called
        configured_agent._get_backend().search.assert_called()
        # Note: Date parameters are not currently passed to backend (feature not implemented yet)
        # The method logs a warning instead

    @pytest.mark.ci_fast
    def test_video_processor_cleanup_on_error(self, configured_agent):
        """Test ContentProcessor cleans up temp files on error"""
        # Mock processor to raise error
        configured_agent.content_processor.process_video_file = Mock(
            side_effect=Exception("Processing failed")
        )

        video_data = b"fake_video_data"

        with pytest.raises(Exception, match="Processing failed"):
            configured_agent._search_by_video(
                video_data, "test.mp4", tenant_id="test_tenant", ranking="binary_binary"
            )

    def test_image_processor_with_different_formats(self, configured_agent):
        """Test image processing with different file formats"""
        # Mock processor
        configured_agent.content_processor.process_image_file = Mock(
            return_value=np.random.rand(128)
        )

        # Test different image formats
        for format_ext in ["jpg", "png", "jpeg", "webp"]:
            image_data = b"fake_image_data"
            results = configured_agent._search_by_image(
                image_data,
                f"test.{format_ext}",
                tenant_id="test_tenant",
                ranking="binary_binary",
            )
            assert isinstance(results, list)
            configured_agent.content_processor.process_image_file.assert_called_with(
                image_data, f"test.{format_ext}"
            )

    @pytest.mark.ci_fast
    def test_relationship_aware_search_params_validation(self, configured_agent):
        """Test RelationshipAwareSearchParams validation"""
        from cogniverse_agents.search_agent import (
            RelationshipAwareSearchParams,
        )

        # Test with minimal parameters
        params = RelationshipAwareSearchParams(
            query="test query", tenant_id="test_tenant"
        )
        assert params.query == "test query"
        assert params.tenant_id == "test_tenant"
        assert params.top_k == 10  # default
        assert params.use_relationship_boost is True  # default

        # Test with full parameters
        params_full = RelationshipAwareSearchParams(
            query="enhanced query",
            tenant_id="test_tenant",
            original_query="original query",
            enhanced_query="enhanced version",
            entities=[{"text": "test", "label": "TEST"}],
            relationships=[{"type": "ACTION", "subject": "test"}],
            top_k=15,
            ranking_strategy="float_binary",
            start_date="2024-01-01",
            end_date="2024-01-31",
            confidence_threshold=0.8,
            use_relationship_boost=False,
        )

        assert params_full.query == "enhanced query"
        assert params_full.top_k == 15
        assert params_full.ranking_strategy == "float_binary"
        assert params_full.confidence_threshold == 0.8
        assert params_full.use_relationship_boost is False

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    @pytest.mark.ci_fast
    def test_search_input_accepts_enrichment_fields(
        self, mock_get_config, mock_registry, mock_encoder_factory
    ):
        """SearchInput accepts the enrichment fields the orchestrator threads
        from preprocessing agents, and they round-trip as the typed contract."""
        from cogniverse_agents.search_agent import SearchInput

        mock_config = {
            "active_video_profile": "video_embeddinggemma2_sv_chunk_30s",
            "video_processing_profiles": {
                "video_embeddinggemma2_sv_chunk_30s": {
                    "embedding_model": "google/embeddinggemma-2",
                    "embedding_type": "single_vector",
                }
            },
        }
        mock_get_config.return_value = mock_config

        enriched = SearchInput(
            query="robots playing soccer in competitions",
            tenant_id="test_tenant",
            enhanced_query=(
                "autonomous robots demonstrating advanced soccer skills in "
                "competitive tournaments"
            ),
            entities=[
                {"text": "robots", "label": "TECHNOLOGY", "confidence": 0.9},
                {"text": "soccer", "label": "SPORT", "confidence": 0.8},
                {"text": "competitions", "label": "EVENT", "confidence": 0.85},
            ],
            relationships=[
                {"subject": "robots", "relation": "playing", "object": "soccer"},
                {"subject": "soccer", "relation": "in", "object": "competitions"},
            ],
        )

        assert enriched.enhanced_query != enriched.query
        assert len(enriched.entities) == 3
        assert len(enriched.relationships) == 2


@pytest.mark.unit
class TestSearchAgentEnsembleSearch:
    """Test ensemble search with RRF fusion"""

    @pytest.fixture
    def mock_config_with_profiles(self):
        """Mock configuration with multiple profiles"""
        return {
            "active_video_profile": "video_embeddinggemma2_sv_chunk_30s",
            "backend": {
                "profiles": {
                    "profile1": {
                        "embedding_model": "google/embeddinggemma-2",
                        "embedding_type": "single_vector",
                    },
                    "profile2": {
                        "embedding_model": "vidore/colqwen-omni",
                        "embedding_type": "video_based",
                    },
                    "profile3": {
                        "embedding_model": "google/embeddinggemma-2",
                        "embedding_type": "video_based",
                    },
                }
            },
        }

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    @pytest.mark.ci_fast
    def test_fuse_results_rrf_basic(
        self,
        mock_get_config,
        mock_registry,
        mock_encoder_factory,
        mock_config_with_profiles,
    ):
        """Test basic RRF fusion of results from multiple profiles"""
        mock_get_config.return_value = mock_config_with_profiles
        mock_search_backend = Mock()
        mock_registry.return_value.get_search_backend.return_value = mock_search_backend
        mock_encoder_factory.create_encoder.return_value = Mock()

        agent = SearchAgent(
            deps=SearchAgentDeps(),
            schema_loader=mock_schema_loader,
            config_manager=_memory_config_manager(),
        )

        # Create mock results from two profiles
        profile_results = {
            "profile1": [
                {"id": "doc1", "score": 0.9},
                {"id": "doc2", "score": 0.8},
                {"id": "doc3", "score": 0.7},
            ],
            "profile2": [
                {"id": "doc2", "score": 0.85},  # Same doc, different rank
                {"id": "doc1", "score": 0.75},  # Same doc, different rank
                {"id": "doc4", "score": 0.70},  # New doc
            ],
        }

        fused = agent._fuse_results_rrf(profile_results, k=60, top_k=10)

        # Validate structure
        assert len(fused) <= 10
        assert all("rrf_score" in result for result in fused)
        assert all("profile_ranks" in result for result in fused)
        assert all("num_profiles" in result for result in fused)

        # Doc1 and doc2 should rank higher (appear in both profiles)
        assert fused[0]["id"] in ["doc1", "doc2"]
        assert fused[0]["num_profiles"] == 2

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    @pytest.mark.ci_fast
    def test_fuse_results_rrf_formula(
        self,
        mock_get_config,
        mock_registry,
        mock_encoder_factory,
        mock_config_with_profiles,
    ):
        """Test RRF formula: score(doc) = Σ (1 / (k + rank))"""
        mock_get_config.return_value = mock_config_with_profiles
        mock_search_backend = Mock()
        mock_registry.return_value.get_search_backend.return_value = mock_search_backend
        mock_encoder_factory.create_encoder.return_value = Mock()

        agent = SearchAgent(
            deps=SearchAgentDeps(),
            schema_loader=mock_schema_loader,
            config_manager=_memory_config_manager(),
        )

        # Single profile result
        profile_results = {
            "profile1": [
                {"id": "doc1", "score": 0.9},  # rank 0
            ]
        }

        k = 60
        fused = agent._fuse_results_rrf(profile_results, k=k, top_k=10)

        # Expected RRF score: 1 / (60 + 0) = 1/60 ≈ 0.01667
        expected_score = 1.0 / (k + 0)
        assert abs(fused[0]["rrf_score"] - expected_score) < 0.001

        # Two profiles, same doc at different ranks
        profile_results = {
            "profile1": [{"id": "doc1", "score": 0.9}],  # rank 0
            "profile2": [
                {"id": "other", "score": 1.0},
                {"id": "doc1", "score": 0.8},
            ],  # rank 1
        }

        fused = agent._fuse_results_rrf(profile_results, k=k, top_k=10)

        # Expected RRF score: 1/(60+0) + 1/(60+1) ≈ 0.01667 + 0.01639 = 0.03306
        expected_score = (1.0 / (k + 0)) + (1.0 / (k + 1))
        doc1_result = next(r for r in fused if r["id"] == "doc1")
        assert abs(doc1_result["rrf_score"] - expected_score) < 0.001

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    @pytest.mark.ci_fast
    def test_fuse_results_rrf_sorting(
        self,
        mock_get_config,
        mock_registry,
        mock_encoder_factory,
        mock_config_with_profiles,
    ):
        """Test that RRF fusion sorts by RRF score correctly"""
        mock_get_config.return_value = mock_config_with_profiles
        mock_search_backend = Mock()
        mock_registry.return_value.get_search_backend.return_value = mock_search_backend
        mock_encoder_factory.create_encoder.return_value = Mock()

        agent = SearchAgent(
            deps=SearchAgentDeps(),
            schema_loader=mock_schema_loader,
            config_manager=_memory_config_manager(),
        )

        # Create results where doc2 appears in both (should rank #1)
        profile_results = {
            "profile1": [
                {"id": "doc1", "score": 1.0},  # Only in profile1
                {"id": "doc2", "score": 0.9},  # In both
            ],
            "profile2": [
                {"id": "doc2", "score": 1.0},  # In both (rank 0)
                {"id": "doc3", "score": 0.9},  # Only in profile2
            ],
        }

        fused = agent._fuse_results_rrf(profile_results, k=60, top_k=10)

        # doc2 should be first (appears in both profiles)
        assert fused[0]["id"] == "doc2"
        assert fused[0]["num_profiles"] == 2

        # Verify descending RRF scores
        for i in range(len(fused) - 1):
            assert fused[i]["rrf_score"] >= fused[i + 1]["rrf_score"]

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    @pytest.mark.asyncio
    async def test_process_ensemble_mode_detection(
        self,
        mock_get_config,
        mock_registry,
        mock_encoder_factory,
        mock_config_with_profiles,
    ):
        """Test that _process() detects ensemble mode with multiple profiles"""
        from unittest.mock import AsyncMock

        mock_get_config.return_value = mock_config_with_profiles
        mock_search_backend = Mock()
        mock_registry.return_value.get_search_backend.return_value = mock_search_backend
        mock_encoder_factory.create_encoder.return_value = Mock()

        agent = SearchAgent(
            deps=SearchAgentDeps(),
            schema_loader=mock_schema_loader,
            config_manager=_memory_config_manager(),
        )

        # Mock _search_ensemble to avoid actual search (must be AsyncMock)
        agent._search_ensemble = AsyncMock(
            return_value=EnsembleOutcome(
                results=[{"id": "doc1", "rrf_score": 0.5}],
                searched=("profile1", "profile2"),
                degraded=(),
            )
        )

        # Call with multiple profiles
        result = await agent._process_impl(
            SearchInput(
                query="test query",
                tenant_id="test_tenant",
                profiles=["profile1", "profile2"],
                top_k=10,
            )
        )

        # Should detect ensemble mode
        assert result.search_mode == "ensemble"
        assert result.profiles == ["profile1", "profile2"]
        assert result.degraded_profiles == []
        agent._search_ensemble.assert_called_once()

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    @pytest.mark.asyncio
    async def test_process_single_profile_mode(
        self,
        mock_get_config,
        mock_registry,
        mock_encoder_factory,
        mock_config_with_profiles,
    ):
        """Test that _process() uses single profile mode when no profiles specified"""
        mock_get_config.return_value = mock_config_with_profiles
        mock_search_backend = Mock()
        mock_search_backend.search.return_value = []
        mock_registry.return_value.get_search_backend.return_value = mock_search_backend
        mock_query_encoder = Mock()
        mock_query_encoder.encode.return_value = np.random.rand(128)
        mock_encoder_factory.create_encoder.return_value = mock_query_encoder

        agent = SearchAgent(
            deps=SearchAgentDeps(),
            schema_loader=mock_schema_loader,
            config_manager=_memory_config_manager(),
        )

        # Call without profiles parameter
        result = await agent._process_impl(
            SearchInput(
                query="test query",
                tenant_id="test_tenant",
                top_k=10,
            )
        )

        # Should use single profile mode
        assert result.search_mode == "single_profile"
        assert result.profile is not None

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    @pytest.mark.ci_fast
    def test_fuse_results_rrf_top_k_limit(
        self,
        mock_get_config,
        mock_registry,
        mock_encoder_factory,
        mock_config_with_profiles,
    ):
        """Test that RRF fusion respects top_k limit"""
        mock_get_config.return_value = mock_config_with_profiles
        mock_search_backend = Mock()
        mock_registry.return_value.get_search_backend.return_value = mock_search_backend
        mock_encoder_factory.create_encoder.return_value = Mock()

        agent = SearchAgent(
            deps=SearchAgentDeps(),
            schema_loader=mock_schema_loader,
            config_manager=_memory_config_manager(),
        )

        # Create many results
        profile_results = {
            "profile1": [
                {"id": f"doc{i}", "score": 1.0 - (i * 0.01)} for i in range(20)
            ],
            "profile2": [
                {"id": f"doc{i + 10}", "score": 1.0 - (i * 0.01)} for i in range(20)
            ],
        }

        # Request top 5
        fused = agent._fuse_results_rrf(profile_results, k=60, top_k=5)

        # Should return exactly 5 results
        assert len(fused) == 5

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    @pytest.mark.ci_fast
    def test_fuse_results_rrf_empty_profiles(
        self,
        mock_get_config,
        mock_registry,
        mock_encoder_factory,
        mock_config_with_profiles,
    ):
        """Test RRF fusion with empty profile results"""
        mock_get_config.return_value = mock_config_with_profiles
        mock_search_backend = Mock()
        mock_registry.return_value.get_search_backend.return_value = mock_search_backend
        mock_encoder_factory.create_encoder.return_value = Mock()

        agent = SearchAgent(
            deps=SearchAgentDeps(),
            schema_loader=mock_schema_loader,
            config_manager=_memory_config_manager(),
        )

        # Empty results from all profiles
        profile_results = {
            "profile1": [],
            "profile2": [],
        }

        fused = agent._fuse_results_rrf(profile_results, k=60, top_k=10)

        # Should return empty list
        assert len(fused) == 0


@pytest.mark.unit
class TestMultiQueryFusion:
    """Unit tests for multi-query fusion search with RRF."""

    @pytest.fixture
    def agent_with_mock_backend(self):
        """SearchAgent with mocked backend for multi-query fusion testing."""
        mock_config = {
            "active_video_profile": "video_embeddinggemma2_sv_chunk_30s",
            "backend": {
                "profiles": {
                    "video_embeddinggemma2_sv_chunk_30s": {
                        "embedding_model": "google/embeddinggemma-2",
                        "embedding_type": "single_vector",
                    }
                }
            },
        }

        with (
            patch("cogniverse_foundation.config.utils.get_config") as mock_get_config,
            patch(
                "cogniverse_agents.search_agent.get_backend_registry"
            ) as mock_registry,
            patch(
                "cogniverse_core.query.encoders.QueryEncoderFactory"
            ) as mock_encoder_factory,
        ):
            mock_get_config.return_value = mock_config
            mock_search_backend = Mock()
            mock_search_backend.search.return_value = []
            mock_registry.return_value.get_search_backend.return_value = (
                mock_search_backend
            )

            mock_query_encoder = Mock()
            mock_query_encoder.encode.return_value = np.random.rand(128)
            mock_encoder_factory.create_encoder.return_value = mock_query_encoder

            agent = SearchAgent(
                deps=SearchAgentDeps(
                    tenant_id="test_tenant",
                    backend_url="http://localhost",
                    backend_port=8080,
                ),
                schema_loader=mock_schema_loader,
                config_manager=_memory_config_manager(),
            )
            agent._get_backend = lambda: mock_search_backend
            # The encoder is built on first use, after this patch has exited.
            agent.query_encoder = mock_query_encoder
            return agent

    @pytest.mark.ci_fast
    def test_multi_query_fusion_searches_all_variants(self, agent_with_mock_backend):
        """Test _search_multi_query_fusion encodes each variant, searches, and fuses via RRF."""
        agent = agent_with_mock_backend

        searched_queries = []

        def mock_search(query_dict):
            searched_queries.append(query_dict["query"])
            sr = Mock()
            sr.document.id = f"doc_{len(searched_queries)}"
            sr.score = 0.9 - (len(searched_queries) * 0.05)
            sr.document.metadata = {"title": f"Result for {query_dict['query'][:30]}"}
            sr_shared = Mock()
            sr_shared.document.id = "doc_shared"
            sr_shared.score = 0.85
            sr_shared.document.metadata = {"title": "Shared result"}
            return [sr, sr_shared]

        mock_backend = Mock()
        mock_backend.search = mock_search
        agent._get_backend = lambda: mock_backend

        variants = [
            {"name": "original", "query": "robots playing soccer"},
            {
                "name": "relationship_expansion",
                "query": "robots playing soccer (robots playing soccer)",
            },
            {
                "name": "boolean_optimization",
                "query": "robots playing soccer (robots AND soccer)",
            },
        ]

        results = agent._search_multi_query_fusion(
            recorded_query="robots playing soccer",
            query_variants=variants,
            tenant_id="test_tenant",
            modality="video",
            top_k=10,
            rrf_k=60,
            ranking_strategy="binary_binary",
        )

        # All 3 variants were searched
        assert len(searched_queries) == 3

        # doc_shared appears in all 3 searches → should rank first
        assert results[0]["id"] == "doc_shared"
        assert results[0]["num_profiles"] == 3

        # RRF scores are monotonically decreasing
        for i in range(len(results) - 1):
            assert results[i]["rrf_score"] >= results[i + 1]["rrf_score"]

    @pytest.mark.ci_fast
    def test_multi_query_fusion_adds_up_a_source_each_variant_finds_through_another_segment(
        self, agent_with_mock_backend
    ):
        """A profile returning one result per source fuses variants on the
        source, as the ensemble does: every variant ranks video_a first, each
        through a different segment, and video_b second through one segment."""
        from cogniverse_sdk.document import ContentType, Document, SearchResult

        agent = agent_with_mock_backend
        agent.search_config["backend"]["profiles"][
            "video_embeddinggemma2_sv_chunk_30s"
        ]["result_granularity"] = "source"

        def hit(doc_id: str, source_id: str, score: float) -> SearchResult:
            return SearchResult(
                Document(
                    id=doc_id,
                    content_type=ContentType.VIDEO,
                    metadata={"source_id": source_id},
                ),
                score,
            )

        segment_of = {"first wording": 3, "second wording": 17, "third wording": 40}
        backend = Mock()
        backend.search = lambda query_dict: [
            hit(f"video_a_seg_{segment_of[query_dict['query']]}", "video_a", 0.9),
            hit("video_b_seg_0", "video_b", 0.8),
        ]
        agent._get_backend = lambda: backend

        results = agent._search_multi_query_fusion(
            recorded_query="the question",
            query_variants=[
                {"name": "v1", "query": "first wording"},
                {"name": "v2", "query": "second wording"},
                {"name": "v3", "query": "third wording"},
            ],
            tenant_id="test_tenant",
            modality="video",
            top_k=10,
            rrf_k=60,
            ranking_strategy=None,
        )

        assert [(r["source_id"], r["rrf_score"]) for r in results] == [
            ("video_a", 3 / 60),
            ("video_b", 3 / 61),
        ]
        assert results[0]["profile_ranks"] == {"v1": 0, "v2": 0, "v3": 0}

    @pytest.mark.ci_fast
    def test_multi_query_fusion_empty_results(self, agent_with_mock_backend):
        """Test _search_multi_query_fusion with variants that return no results."""
        agent = agent_with_mock_backend
        mock_backend = Mock()
        mock_backend.search = lambda q: []
        agent._get_backend = lambda: mock_backend

        results = agent._search_multi_query_fusion(
            recorded_query="robots playing soccer",
            query_variants=[
                {"name": "original", "query": "nonexistent topic xyz"},
                {"name": "expansion", "query": "nonexistent topic xyz expanded"},
            ],
            tenant_id="test_tenant",
            modality="video",
            top_k=10,
            rrf_k=60,
            ranking_strategy="binary_binary",
        )

        assert isinstance(results, list)
        assert len(results) == 0

    @pytest.mark.ci_fast
    def test_multi_query_fusion_raises_when_all_variants_fail(
        self, agent_with_mock_backend
    ):
        """Every variant leg hitting a dead backend is an outage, not "no
        matches" — it must raise, not flatten to [] (which reads as a clean
        empty result to the caller)."""
        agent = agent_with_mock_backend

        def _dead(query_dict):
            raise RuntimeError("backend connection refused")

        mock_backend = Mock()
        mock_backend.search = _dead
        agent._get_backend = lambda: mock_backend

        with pytest.raises(RuntimeError, match="connection refused"):
            agent._search_multi_query_fusion(
                recorded_query="robots playing soccer",
                query_variants=[
                    {"name": "original", "query": "robots"},
                    {"name": "expansion", "query": "robots and machines"},
                ],
                tenant_id="test_tenant",
                modality="video",
                top_k=10,
                rrf_k=60,
                ranking_strategy="binary_binary",
            )

    @pytest.mark.ci_fast
    def test_multi_query_fusion_partial_failure_returns_survivors(
        self, agent_with_mock_backend
    ):
        """A partial failure (some variants error, at least one succeeds) is not
        a total outage — surviving variants' results are returned."""
        agent = agent_with_mock_backend

        def _flaky(query_dict):
            if "expansion" in query_dict["query"]:
                raise RuntimeError("one leg down")
            sr = Mock()
            sr.document.id = "doc_ok"
            sr.score = 0.9
            sr.document.metadata = {"title": "ok"}
            return [sr]

        mock_backend = Mock()
        mock_backend.search = _flaky
        agent._get_backend = lambda: mock_backend

        results = agent._search_multi_query_fusion(
            recorded_query="robots playing soccer",
            query_variants=[
                {"name": "original", "query": "robots"},
                {"name": "expansion", "query": "robots expansion"},
            ],
            tenant_id="test_tenant",
            modality="video",
            top_k=10,
            rrf_k=60,
            ranking_strategy="binary_binary",
        )
        assert [r["id"] for r in results] == ["doc_ok"]

    @pytest.mark.asyncio
    @pytest.mark.ci_fast
    async def test_ensemble_raises_when_all_profiles_fail(
        self, agent_with_mock_backend
    ):
        """Ensemble mirrors the plain-text path: every profile leg failing is an
        outage, so it raises instead of returning []."""
        agent = agent_with_mock_backend

        def _dead(query_dict):
            raise RuntimeError("backend connection refused")

        mock_backend = Mock()
        mock_backend.search = _dead
        agent._get_backend = lambda: mock_backend

        with pytest.raises(RuntimeError, match="connection refused"):
            await agent._search_ensemble(
                query="robots",
                tenant_id="test_tenant",
                profiles=[agent.active_profile],
                modality="video",
                top_k=10,
            )

    @pytest.mark.ci_fast
    def test_multi_query_fusion_variant_encoder_failure(self, agent_with_mock_backend):
        """Test _search_multi_query_fusion degrades gracefully when one variant's encoding fails."""
        agent = agent_with_mock_backend

        call_count = 0
        original_encode = agent.query_encoder.encode

        def failing_encode(query):
            nonlocal call_count
            call_count += 1
            if "FAIL_THIS_VARIANT" in query:
                raise RuntimeError("Encoder crashed for this variant")
            return original_encode(query)

        agent.query_encoder.encode = failing_encode

        def mock_search(query_dict):
            sr = Mock()
            sr.document.id = f"doc_{hash(query_dict['query']) % 100}"
            sr.score = 0.9
            sr.document.metadata = {"title": f"Result for {query_dict['query'][:30]}"}
            return [sr]

        mock_backend = Mock()
        mock_backend.search = mock_search
        agent._get_backend = lambda: mock_backend

        variants = [
            {"name": "original", "query": "robots playing soccer"},
            {"name": "bad_variant", "query": "FAIL_THIS_VARIANT should crash"},
            {"name": "boolean", "query": "robots AND soccer"},
        ]

        results = agent._search_multi_query_fusion(
            recorded_query="robots playing soccer",
            query_variants=variants,
            tenant_id="test_tenant",
            modality="video",
            top_k=10,
            rrf_k=60,
            ranking_strategy="binary_binary",
        )

        # Should still return results from the 2 successful variants
        assert len(results) > 0

        # RRF metadata should reflect only the surviving variants
        for doc in results:
            assert "rrf_score" in doc
            assert doc["rrf_score"] > 0

    @pytest.mark.ci_fast
    def test_relationship_context_branches_on_variants(self, agent_with_mock_backend):
        """Test search_with_relationship_context uses multi-query fusion when variants present."""
        from cogniverse_agents.search_agent import SearchContext

        agent = agent_with_mock_backend

        def mock_search(query_dict):
            sr = Mock()
            sr.document.id = "doc1"
            sr.score = 0.9
            sr.document.metadata = {"title": "Test"}
            return [sr]

        mock_backend = Mock()
        mock_backend.search = mock_search
        agent._get_backend = lambda: mock_backend

        # With variants → multi-query fusion path
        context_with_variants = SearchContext(
            original_query="robots soccer",
            enhanced_query="robots soccer (enhanced)",
            entities=[],
            relationships=[],
            routing_metadata={"rrf_k": 60},
            confidence=0.8,
            query_variants=[
                {"name": "original", "query": "robots soccer"},
                {"name": "expansion", "query": "robots soccer (expanded)"},
            ],
        )

        result_multi = agent.search_with_relationship_context(
            context_with_variants, tenant_id="test_tenant", top_k=10
        )
        assert result_multi["status"] == "completed"
        assert "query_variants_used" in result_multi
        assert len(result_multi["query_variants_used"]) == 2

        # Without variants → single query path
        context_without_variants = SearchContext(
            original_query="robots soccer",
            enhanced_query="robots soccer (enhanced)",
            entities=[],
            relationships=[],
            routing_metadata={},
            confidence=0.8,
            query_variants=[],
        )

        result_single = agent.search_with_relationship_context(
            context_without_variants, tenant_id="test_tenant", top_k=10
        )
        assert result_single["status"] == "completed"
        assert "query_variants_used" not in result_single

    @pytest.mark.ci_fast
    def test_routing_decision_flows_to_multi_query_fusion(
        self, agent_with_mock_backend
    ):
        """SearchInput.query_variants with len>1 triggers multi-query fusion."""
        import asyncio

        from cogniverse_agents.search_agent import SearchInput

        agent = agent_with_mock_backend

        def mock_search(query_dict):
            sr = Mock()
            sr.document.id = f"doc_{hash(query_dict['query']) % 100}"
            sr.score = 0.9
            sr.document.metadata = {"title": "Test result"}
            sr_shared = Mock()
            sr_shared.document.id = "shared_doc"
            sr_shared.score = 0.85
            sr_shared.document.metadata = {"title": "Shared"}
            return [sr, sr_shared]

        mock_backend = Mock()
        mock_backend.search = mock_search
        agent._get_backend = lambda: mock_backend

        input_data = SearchInput(
            query="robots playing soccer",
            tenant_id="test_tenant",
            top_k=10,
            enhanced_query="robots playing soccer (robots playing soccer)",
            entities=[{"text": "robots", "label": "TECHNOLOGY", "confidence": 0.9}],
            query_variants=[
                {"name": "original", "query": "robots playing soccer"},
                {
                    "name": "relationship_expansion",
                    "query": "robots playing soccer (robots playing soccer)",
                },
            ],
        )

        result = asyncio.run(agent._process_impl(input_data))

        assert result.search_mode == "multi_query_fusion"
        assert result.total_results > 0

    @pytest.mark.ci_fast
    def test_custom_rrf_k_propagates_to_fusion(self, agent_with_mock_backend):
        """Non-default rrf_k in SearchInput flows to _fuse_results_rrf."""
        import asyncio

        from cogniverse_agents.search_agent import SearchInput

        agent = agent_with_mock_backend

        def mock_search(query_dict):
            sr = Mock()
            sr.document.id = f"doc_{hash(query_dict['query']) % 100}"
            sr.score = 0.9
            sr.document.metadata = {"title": "Test result"}
            return [sr]

        mock_backend = Mock()
        mock_backend.search = mock_search
        agent._get_backend = lambda: mock_backend

        captured_k = []
        original_fuse = agent._fuse_results_rrf

        def spy_fuse(profile_results, k=60, top_k=10, fusion_fields=None):
            captured_k.append(k)
            return original_fuse(
                profile_results, k=k, top_k=top_k, fusion_fields=fusion_fields
            )

        agent._fuse_results_rrf = spy_fuse

        custom_rrf_k = 30
        input_data = SearchInput(
            query="robots playing soccer",
            tenant_id="test_tenant",
            top_k=10,
            rrf_k=custom_rrf_k,
            enhanced_query="robots playing soccer",
            query_variants=[
                {"name": "original", "query": "robots playing soccer"},
                {"name": "boolean_optimization", "query": "robots AND soccer"},
            ],
        )

        asyncio.run(agent._process_impl(input_data))

        assert len(captured_k) == 1, (
            f"Expected _fuse_results_rrf called once, got {len(captured_k)}"
        )
        assert captured_k[0] == custom_rrf_k, (
            f"Expected rrf_k={custom_rrf_k} passed to _fuse_results_rrf, "
            f"got rrf_k={captured_k[0]}"
        )

    @staticmethod
    def _filter_recording_backend(agent) -> list:
        """Each search the agent runs, as (query, filters) of its query dict."""
        searched: list = []

        def search(query_dict):
            searched.append((query_dict["query"], query_dict["filters"]))
            return []

        backend = Mock()
        backend.search = search
        agent._get_backend = lambda: backend
        return searched

    @pytest.mark.ci_fast
    @pytest.mark.parametrize(
        "variants",
        [
            [],
            [
                {"name": "original", "query": "robots playing soccer"},
                {"name": "boolean_optimization", "query": "robots AND soccer"},
            ],
        ],
        ids=["one_query", "query_variants"],
    )
    def test_every_search_of_a_request_runs_under_its_dates_and_field_filters(
        self, agent_with_mock_backend, variants
    ):
        import asyncio

        from cogniverse_agents.search_agent import SearchInput

        agent = agent_with_mock_backend
        searched = self._filter_recording_backend(agent)

        asyncio.run(
            agent._process_impl(
                SearchInput(
                    query="robots playing soccer",
                    tenant_id="test_tenant",
                    top_k=10,
                    rewrite_query=False,
                    enhanced_query="robots playing soccer",
                    query_variants=variants,
                    start_date="2024-01-01",
                    filters={"origin": "saved"},
                )
            )
        )

        held = {"creation_timestamp": {"gte": 1704067200000}, "origin": "saved"}
        assert sorted(searched, key=lambda search: search[0]) == [
            (query, held)
            for query in sorted(
                [variant["query"] for variant in variants] or ["robots playing soccer"]
            )
        ]

    @pytest.mark.ci_fast
    def test_relationship_variants_search_under_the_requested_dates(
        self, agent_with_mock_backend
    ):
        from cogniverse_agents.search_agent import SearchContext

        agent = agent_with_mock_backend
        searched = self._filter_recording_backend(agent)

        agent.search_with_relationship_context(
            SearchContext(
                original_query="robots soccer",
                enhanced_query="robots soccer (enhanced)",
                entities=[],
                relationships=[],
                routing_metadata={"rrf_k": 60},
                confidence=0.8,
                query_variants=[
                    {"name": "original", "query": "robots soccer"},
                    {"name": "expansion", "query": "robots soccer (expanded)"},
                ],
            ),
            tenant_id="test_tenant",
            top_k=10,
            start_date="2024-01-01",
            end_date="2024-01-31",
        )

        held = {"creation_timestamp": {"gte": 1704067200000, "lte": 1706659200000}}
        assert sorted(searched, key=lambda search: search[0]) == [
            ("robots soccer", held),
            ("robots soccer (expanded)", held),
        ]


@pytest.mark.unit
class TestEnsembleVsFusionPaths:
    """
    Verify ensemble (multi-profile) and multi-query fusion (multi-variant) are
    structurally disjoint entry paths that cannot overlap.

    - Ensemble: _process_impl(SearchInput) → _search_ensemble()
      Triggered by SearchInput.profiles with len > 1
    - Multi-query fusion: _process_impl(SearchInput) → _search_multi_query_fusion()
      Triggered by SearchInput.query_variants with len > 1
    """

    @pytest.fixture
    def agent_with_mock_backend(self):
        """SearchAgent with mocked backend for path exclusivity testing."""
        mock_config = {
            "active_video_profile": "video_embeddinggemma2_sv_chunk_30s",
            "video_processing_profiles": {
                "video_embeddinggemma2_sv_chunk_30s": {
                    "embedding_model": "google/embeddinggemma-2",
                    "embedding_type": "single_vector",
                }
            },
            "backend": {
                "profiles": {
                    "video_embeddinggemma2_sv_chunk_30s": {
                        "embedding_model": "google/embeddinggemma-2",
                        "embedding_type": "single_vector",
                    }
                }
            },
        }

        with (
            patch("cogniverse_foundation.config.utils.get_config") as mock_get_config,
            patch(
                "cogniverse_agents.search_agent.get_backend_registry"
            ) as mock_registry,
            patch(
                "cogniverse_core.query.encoders.QueryEncoderFactory"
            ) as mock_encoder_factory,
        ):
            mock_get_config.return_value = mock_config
            mock_search_backend = Mock()
            mock_search_backend.search.return_value = []
            mock_registry.return_value.get_search_backend.return_value = (
                mock_search_backend
            )

            mock_query_encoder = Mock()
            mock_query_encoder.encode.return_value = np.random.rand(128)
            mock_encoder_factory.create_encoder.return_value = mock_query_encoder

            agent = SearchAgent(
                deps=SearchAgentDeps(
                    tenant_id="test_tenant",
                    backend_url="http://localhost",
                    backend_port=8080,
                ),
                schema_loader=mock_schema_loader,
                config_manager=_memory_config_manager(),
            )
            agent._get_backend = lambda: mock_search_backend
            # The encoder is built on first use, after this patch has exited.
            agent.query_encoder = mock_query_encoder
            return agent

    @pytest.mark.ci_fast
    def test_search_input_carries_preprocessing_enrichment(self):
        """SearchInput exposes enrichment fields the orchestrator threads
        from EntityExtractionAgent and QueryEnhancementAgent."""
        from cogniverse_agents.search_agent import SearchInput

        input_fields = set(SearchInput.model_fields.keys())
        for field in ("enhanced_query", "entities", "relationships", "query_variants"):
            assert field in input_fields, (
                f"SearchInput is missing enrichment field {field!r}; "
                f"orchestrator relies on it. Fields: {input_fields}"
            )

    @pytest.mark.ci_fast
    def test_ensemble_path_does_not_trigger_fusion(self, agent_with_mock_backend):
        """search_with_relationship_context with empty variants uses single-query, not fusion."""
        agent = agent_with_mock_backend

        fusion_called = []
        original_fusion = agent._search_multi_query_fusion

        def spy_fusion(*args, **kwargs):
            fusion_called.append(True)
            return original_fusion(*args, **kwargs)

        agent._search_multi_query_fusion = spy_fusion

        from cogniverse_agents.search_agent import SearchContext

        ctx = SearchContext(
            original_query="test query",
            enhanced_query="test query",
            entities=[],
            relationships=[],
            routing_metadata={},
            confidence=0.9,
            query_variants=[],  # Empty → single-query path
        )

        agent.search_with_relationship_context(ctx, tenant_id="test_tenant", top_k=5)

        assert len(fusion_called) == 0, (
            "Expected _search_multi_query_fusion NOT called when query_variants is empty"
        )

    @pytest.mark.ci_fast
    def test_fusion_path_uses_single_profile(self, agent_with_mock_backend):
        """SearchInput with query_variants uses fusion, not ensemble."""
        import asyncio

        from cogniverse_agents.search_agent import SearchInput

        agent = agent_with_mock_backend

        ensemble_called = []
        original_ensemble = agent._search_ensemble

        def spy_ensemble(*args, **kwargs):
            ensemble_called.append(True)
            return original_ensemble(*args, **kwargs)

        agent._search_ensemble = spy_ensemble

        def mock_search(query_dict):
            sr = Mock()
            sr.document.id = f"doc_{hash(query_dict['query']) % 100}"
            sr.score = 0.9
            sr.document.metadata = {"title": "Test"}
            return [sr]

        mock_backend = Mock()
        mock_backend.search = mock_search
        agent._get_backend = lambda: mock_backend

        input_data = SearchInput(
            query="robots playing soccer",
            tenant_id="test_tenant",
            top_k=10,
            enhanced_query="robots playing soccer",
            query_variants=[
                {"name": "original", "query": "robots playing soccer"},
                {"name": "boolean", "query": "robots AND soccer"},
            ],
        )

        asyncio.run(agent._process_impl(input_data))

        assert len(ensemble_called) == 0, (
            "Expected _search_ensemble NOT called when query_variants is set "
            "(should use _search_multi_query_fusion instead)"
        )


class _DecidingRewriter:
    """Stand-in for the dispatcher's rewrite module returning a fixed decision."""

    def __init__(self, refers_to_history, rewritten_query):
        self.prediction = dspy.Prediction(
            refers_to_history=refers_to_history, rewritten_query=rewritten_query
        )
        self.calls = []

    async def acall(self, query, conversation_history):
        self.calls.append((query, conversation_history))
        return self.prediction


def _rewrite_dispatcher(rewriter):
    from cogniverse_runtime.agent_dispatcher import AgentDispatcher

    dispatcher = AgentDispatcher(
        agent_registry=Mock(),
        config_manager=Mock(),
        schema_loader=Mock(),
    )
    dispatcher._query_rewriter = rewriter
    return dispatcher


_HISTORY = [
    {"role": "user", "content": "catching"},
    {"role": "assistant", "content": "Found 10 results for 'catching'"},
]


@pytest.mark.unit
class TestConversationalQueryRewrite:
    """Test conversational query rewriting for multi-turn search."""

    @pytest.mark.ci_fast
    def test_rewrite_signature_has_correct_fields(self):
        """The decision reads the query alone and is bound to its two-value
        vocabulary; the rewrite reads the query and the history."""
        from typing import Literal

        from cogniverse_agents.search_agent import (
            ConversationalQueryRewriteSignature,
            HistoryReferenceSignature,
        )

        assert list(HistoryReferenceSignature.input_fields) == ["query"]
        assert list(HistoryReferenceSignature.output_fields) == ["refers_to_history"]
        assert (
            HistoryReferenceSignature.output_fields["refers_to_history"].annotation
            == Literal["self_contained", "refers_back"]
        )
        assert list(ConversationalQueryRewriteSignature.input_fields) == [
            "query",
            "conversation_history",
        ]
        assert list(ConversationalQueryRewriteSignature.output_fields) == [
            "rewritten_query"
        ]

    @pytest.mark.ci_fast
    @pytest.mark.asyncio
    async def test_no_rewrite_without_history(self):
        """Without history the query is returned and the rewriter never runs."""
        rewriter = _DecidingRewriter("refers_back", "a different query")
        dispatcher = _rewrite_dispatcher(rewriter)

        assert await dispatcher._resolve_history_query("catching", []) == "catching"
        assert await dispatcher._resolve_history_query("catching", None) == "catching"
        assert rewriter.calls == []

    @pytest.mark.ci_fast
    @pytest.mark.asyncio
    async def test_rewrite_failure_raises(self):
        """When rewrite module raises, error propagates (no silent fallback)."""
        broken_module = Mock()
        broken_module.acall = AsyncMock(side_effect=RuntimeError("LLM unavailable"))
        dispatcher = _rewrite_dispatcher(broken_module)

        with pytest.raises(RuntimeError, match="LLM unavailable"):
            await dispatcher._rewrite_query_with_history(
                "show me more",
                [{"role": "user", "content": "cat videos"}],
            )

    @pytest.mark.ci_fast
    def test_conversational_query_rewrite_resolves_references(self):
        """A refers_back decision hands the query and history to the rewrite."""
        from cogniverse_agents.search_agent import ConversationalQueryRewriteModule

        module = ConversationalQueryRewriteModule()
        module.decide = Mock(
            return_value=dspy.Prediction(refers_to_history="refers_back")
        )
        module.rewriter = Mock(
            return_value=dspy.Prediction(rewritten_query="longer cat videos")
        )

        result = module.forward(
            query="show me longer ones",
            conversation_history="user: search for cat videos\nagent: Found 5 results",
        )

        assert (result.refers_to_history, result.rewritten_query) == (
            "refers_back",
            "longer cat videos",
        )
        module.decide.assert_called_once_with(query="show me longer ones")
        module.rewriter.assert_called_once_with(
            query="show me longer ones",
            conversation_history="user: search for cat videos\nagent: Found 5 results",
        )

    @pytest.mark.ci_fast
    def test_self_contained_decision_skips_the_rewrite(self):
        """A self_contained decision returns the query verbatim; the history
        never reaches an LM call."""
        from cogniverse_agents.search_agent import ConversationalQueryRewriteModule

        module = ConversationalQueryRewriteModule()
        module.decide = Mock(
            return_value=dspy.Prediction(refers_to_history="self_contained")
        )
        module.rewriter = Mock(side_effect=AssertionError("must not rewrite"))

        result = module.forward(
            query="catching",
            conversation_history="user: a snow shovel\nassistant: Found 10 results",
        )

        assert (result.refers_to_history, result.rewritten_query) == (
            "self_contained",
            "catching",
        )
        module.decide.assert_called_once_with(query="catching")

    @pytest.mark.ci_fast
    @pytest.mark.asyncio
    async def test_standalone_query_unchanged_with_history(self):
        """A self_contained decision returns the original query verbatim, even
        when the predictor's text added content from earlier turns."""
        rewriter = _DecidingRewriter(
            "self_contained", "What is the man doing in the snowy setting?"
        )
        dispatcher = _rewrite_dispatcher(rewriter)

        resolved = await dispatcher._rewrite_query_with_history("catching", _HISTORY)

        assert resolved == "catching"
        assert rewriter.calls == [
            ("catching", "user: catching\nassistant: Found 10 results for 'catching'")
        ]

    @pytest.mark.ci_fast
    @pytest.mark.asyncio
    async def test_refers_back_decision_returns_the_rewritten_query(self):
        rewriter = _DecidingRewriter("refers_back", "  more catching clips  ")
        dispatcher = _rewrite_dispatcher(rewriter)

        resolved = await dispatcher._rewrite_query_with_history(
            "more like those", _HISTORY
        )

        assert resolved == "more catching clips"

    @pytest.mark.ci_fast
    @pytest.mark.asyncio
    async def test_refers_back_decision_without_a_rewrite_raises(self):
        """A refers_back decision with no text is a malformed prediction; the
        unresolved query is not searched in its place."""
        dispatcher = _rewrite_dispatcher(_DecidingRewriter("refers_back", "  "))

        with pytest.raises(ValueError) as raised:
            await dispatcher._rewrite_query_with_history("more like those", _HISTORY)

        assert str(raised.value) == (
            "Conversational rewrite decided 'more like those' refers back to the "
            "conversation but returned no rewritten query"
        )


# Every follow-up query the suite drives through the history rewrite.
SUITE_FOLLOW_UPS = (
    "show me more like those",
    "find longer ones",
    "show me the recipes from those",
    "Tell me more about the first one",
    "and the blue one",
    "show me more",
    "show me longer ones",
    "filter by Italian cuisine",
    "which ones are under 10 minutes",
    "answer2",
)


@pytest.mark.unit
@pytest.mark.ci_fast
class TestFollowUpDetection:
    """``needs_history_rewrite`` keeps the LM rewrite for anything that may
    lean on an earlier turn and drops it only for a standalone query."""

    @pytest.mark.parametrize("query", SUITE_FOLLOW_UPS)
    def test_every_suite_follow_up_keeps_the_rewrite(self, query):
        from cogniverse_agents.search_agent import needs_history_rewrite

        assert needs_history_rewrite(query) is True

    @pytest.mark.parametrize(
        "query",
        [
            "search for dog videos",
            "search for sports clips",
            "find videos about Marie Curie discovering radium",
            "what is the capital of France",
            # "it" and "what" inside longer words are not the words
            "itinerary planning videos for Japan",
            "whatever happened at the 1998 final",
        ],
    )
    def test_a_standalone_query_drops_the_rewrite(self, query):
        from cogniverse_agents.search_agent import needs_history_rewrite

        assert needs_history_rewrite(query) is False

    @pytest.mark.parametrize(
        ("query", "rule"),
        [
            ("show me cooking videos from her channel", "reference word"),
            ("and videos about volcanoes", "single-word opening"),
            ("what about golden retrievers", "two-word opening"),
            ("in French", "elliptical length"),
            ("cooking videos please", "elliptical length"),
            ("vidéos de cuisine italienne", "non-English"),
        ],
    )
    def test_each_rule_alone_keeps_the_rewrite(self, query, rule):
        """Each query matches exactly one rule, so removing that rule turns
        its case red."""
        from cogniverse_agents import search_agent

        words = query.lower().replace("é", "e").split()
        matched = {
            "reference word": any(
                w in search_agent.FOLLOW_UP_REFERENCE_WORDS for w in words
            ),
            "single-word opening": (words[0],) in search_agent.FOLLOW_UP_OPENINGS,
            "two-word opening": tuple(words[:2]) in search_agent.FOLLOW_UP_OPENINGS,
            "elliptical length": len(words)
            <= search_agent.FOLLOW_UP_MAX_ELLIPTICAL_WORDS,
            "non-English": not query.isascii(),
        }
        assert {name for name, hit in matched.items() if hit} == {rule}
        assert search_agent.needs_history_rewrite(query) is True


def _dead_lm_dispatcher():
    """A dispatcher whose history rewriter calls an LM on a port nothing
    listens on, so any rewrite that reaches the LM fails at connect."""
    from cogniverse_agents.search_agent import ConversationalQueryRewriteModule
    from cogniverse_foundation.config.body_bounded_lm import BodyBoundedLM
    from cogniverse_runtime.agent_dispatcher import AgentDispatcher

    dispatcher = AgentDispatcher(
        agent_registry=Mock(), config_manager=Mock(), schema_loader=Mock()
    )
    dispatcher._query_rewriter = ConversationalQueryRewriteModule()
    dispatcher._query_rewriter.set_lm(
        BodyBoundedLM(
            "openai/followup-unreachable",
            api_base="http://127.0.0.1:29071/v1",
            api_key="test",
            num_retries=0,
            timeout=1,
            cache=False,
        )
    )
    return dispatcher


DEAD_LM_ERROR = (
    "litellm.InternalServerError: InternalServerError: OpenAIException "
    "- Connection error."
)
HISTORY = [
    {"role": "user", "content": "search for cat videos"},
    {"role": "assistant", "content": "Found 5 cat video results"},
]


@pytest.mark.unit
@pytest.mark.ci_fast
class TestHistoryRewriteSkipsStandaloneQueries:
    """The dispatcher's history rewrite against a real, unreachable LM: a
    standalone query never reaches it, a follow-up always does."""

    @pytest.mark.asyncio
    async def test_a_standalone_query_returns_as_asked_without_the_lm(self):
        dispatcher = _dead_lm_dispatcher()

        assert (
            await dispatcher._rewrite_query_with_history(
                "search for dog videos", HISTORY
            )
            == "search for dog videos"
        )
        assert (
            await dispatcher._resolve_history_query("search for dog videos", HISTORY)
            == "search for dog videos"
        )

    @pytest.mark.asyncio
    async def test_a_follow_up_still_fails_loud_when_the_lm_is_down(self):
        import litellm

        dispatcher = _dead_lm_dispatcher()

        with pytest.raises(litellm.InternalServerError) as refused:
            await dispatcher._rewrite_query_with_history("show me more", HISTORY)

        assert str(refused.value) == DEAD_LM_ERROR

    @pytest.mark.asyncio
    async def test_concurrent_mixed_turns_each_get_their_own_outcome(self):
        """Standalone and follow-up turns interleaved on one dispatcher: every
        standalone comes back as asked and every follow-up fails at the LM."""
        import litellm

        dispatcher = _dead_lm_dispatcher()
        queries = [
            f"search for dog videos {i}" if i % 2 else f"show me more like those {i}"
            for i in range(8)
        ]
        gate = asyncio.Barrier(len(queries))

        async def _turn(query):
            await gate.wait()
            return await dispatcher._rewrite_query_with_history(query, HISTORY)

        outcomes = await asyncio.gather(
            *(_turn(q) for q in queries), return_exceptions=True
        )

        assert [
            outcome if isinstance(outcome, str) else type(outcome)
            for outcome in outcomes
        ] == [
            query if query.startswith("search") else litellm.InternalServerError
            for query in queries
        ]
        assert {
            str(outcome) for outcome in outcomes if not isinstance(outcome, str)
        } == {DEAD_LM_ERROR}


@pytest.mark.unit
class TestDateFilter:
    """SearchAgent._build_date_filter converts ISO date strings into a
    creation_timestamp epoch-MILLISECONDS range the Vespa backend pushes into
    the query. Milliseconds match what ingestion writes
    (ingestion_client: int(time.time() * 1000))."""

    def test_both_bounds_to_epoch_ms_range(self):
        # 2024-01-01T00:00:00Z = 1704067200000 ms; 2024-01-31 = 1706659200000 ms
        f = SearchAgent._build_date_filter("2024-01-01", "2024-01-31")
        assert f == {"creation_timestamp": {"gte": 1704067200000, "lte": 1706659200000}}

    def test_only_start(self):
        assert SearchAgent._build_date_filter("2024-01-01", None) == {
            "creation_timestamp": {"gte": 1704067200000}
        }

    def test_only_end(self):
        assert SearchAgent._build_date_filter(None, "2024-01-31") == {
            "creation_timestamp": {"lte": 1706659200000}
        }

    def test_no_dates_returns_empty(self):
        assert SearchAgent._build_date_filter(None, None) == {}

    def test_datetime_with_time_and_tz_is_honored(self):
        # 2024-01-01T12:00:00Z = 1704110400000 ms
        assert SearchAgent._build_date_filter("2024-01-01T12:00:00+00:00", None) == {
            "creation_timestamp": {"gte": 1704110400000}
        }

    def test_unparseable_date_raises_rather_than_dropping(self):
        with pytest.raises(ValueError):
            SearchAgent._build_date_filter("not-a-date", None)

    def test_epoch_seconds_int_is_coerced_to_milliseconds(self):
        # 1704067200 s (2024-01-01) must become 1704067200000 ms, not be treated
        # as ms (which would land the bound near 1970 and empty the filter).
        f = SearchAgent._build_date_filter(1704067200, 1706659200)
        assert f == {"creation_timestamp": {"gte": 1704067200000, "lte": 1706659200000}}

    def test_epoch_milliseconds_int_passes_through(self):
        f = SearchAgent._build_date_filter(1704067200000, None)
        assert f == {"creation_timestamp": {"gte": 1704067200000}}


@pytest.mark.unit
class TestDspyConfidenceGate:
    """The DSPy query-rewrite gate must coerce a label confidence so a real
    LM returning "high" still applies the enhanced query."""

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    @pytest.mark.asyncio
    async def test_label_confidence_applies_enhanced_query(
        self, mock_get_config, mock_registry, mock_encoder_factory
    ):
        import types

        mock_config = {
            "active_video_profile": "video_embeddinggemma2_sv_chunk_30s",
            "video_processing_profiles": {
                "video_embeddinggemma2_sv_chunk_30s": {
                    "embedding_model": "google/embeddinggemma-2",
                    "embedding_type": "single_vector",
                }
            },
        }
        mock_registry.return_value.get_search_backend.return_value = Mock()
        mock_get_config.return_value = mock_config
        mock_encoder_factory.create_encoder.return_value = Mock()

        agent = SearchAgent(
            deps=SearchAgentDeps(backend_url="http://localhost", backend_port=8080),
            schema_loader=mock_schema_loader,
            config_manager=_memory_config_manager(),
        )

        agent.call_dspy = AsyncMock(
            return_value=types.SimpleNamespace(
                enhanced_query="enhanced cats", confidence="high"
            )
        )
        captured = {}

        def _capture(query, **kwargs):
            captured["query"] = query
            return []

        agent._search_by_text = Mock(side_effect=_capture)

        await agent._process_impl(
            SearchInput(query="find cats", tenant_id="test_tenant", modality="video")
        )

        assert captured["query"] == "enhanced cats"


class TestEnsembleEncodingConcurrency:
    """_search_ensemble must encode per-profile query embeddings concurrently
    (off the event loop), not serially on it."""

    @pytest.mark.asyncio
    async def test_profiles_encode_concurrently(self, monkeypatch):
        import asyncio
        import threading
        from types import SimpleNamespace

        from cogniverse_core.query import encoders as enc_mod

        # A barrier of 2 only releases once BOTH profile encodings are in
        # flight. If the encodes run serially on the event loop (the bug), the
        # first blocks here until the barrier times out -> both legs degrade
        # with encode_failed.
        barrier = threading.Barrier(2, timeout=5)

        def blocking_encode(_query):
            barrier.wait()
            return np.zeros((2, 128), dtype=np.float32)

        agent = SearchAgent.__new__(SearchAgent)
        agent._backend_type = "vespa"
        agent.active_profile = "p_active"
        agent.query_encoder = SimpleNamespace(encode=blocking_encode)
        agent.search_config = {
            "backend": {
                "profiles": {
                    "p_active": {"embedding_model": "m_active"},
                    "p_other": {"embedding_model": "m_other"},
                }
            }
        }
        monkeypatch.setattr(
            enc_mod.QueryEncoderFactory,
            "create_encoder",
            lambda *a, **k: SimpleNamespace(encode=blocking_encode),
        )

        def embedding_search(query_dict):
            # A strategy that reads embeddings encodes through the encoder
            # the leg was handed.
            query_dict["query_encoder"].encode(query_dict["query"])
            return []

        agent._get_backend = lambda: SimpleNamespace(search=embedding_search)
        agent._build_date_filter = lambda _s, _e: None

        outcome = await asyncio.wait_for(
            agent._search_ensemble(
                "q",
                tenant_id="t:t",
                profiles=["p_active", "p_other"],
                modality="video",
                top_k=5,
            ),
            timeout=8,
        )

        assert outcome.results == []
        assert outcome.searched == ("p_active", "p_other")
        assert outcome.degraded == ()


@pytest.mark.unit
class TestProcessImplEventLoopOffload:
    """The default (non-ensemble) search paths must run their synchronous
    encode+Vespa work off the event loop."""

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    @pytest.mark.asyncio
    async def test_text_search_runs_off_the_event_loop(
        self,
        mock_get_config,
        mock_registry,
        mock_encoder_factory,
    ):
        """_process_impl must execute _search_by_text on a worker thread and
        keep the event loop ticking while the 0.3s synchronous search runs."""
        import asyncio
        import threading
        import time

        mock_get_config.return_value = {
            "active_video_profile": "video_embeddinggemma2_sv_chunk_30s",
            "video_processing_profiles": {
                "video_embeddinggemma2_sv_chunk_30s": {
                    "embedding_model": "m",
                    "embedding_type": "single_vector",
                }
            },
        }
        mock_registry.return_value.get_search_backend.return_value = Mock()
        mock_encoder_factory.create_encoder.return_value = Mock()

        agent = SearchAgent(
            deps=SearchAgentDeps(),
            schema_loader=mock_schema_loader,
            config_manager=_memory_config_manager(),
        )

        seen = {}

        def slow_sync_search(**kwargs):
            seen["thread"] = threading.current_thread()
            time.sleep(0.3)
            return []

        agent._search_by_text = slow_sync_search

        ticks = 0

        async def _heartbeat():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.02)
                ticks += 1

        hb = asyncio.create_task(_heartbeat())
        try:
            result = await agent._process_impl(
                SearchInput(
                    query="test query",
                    enhanced_query="test query",
                    tenant_id="test:unit",
                    top_k=5,
                )
            )
        finally:
            hb.cancel()

        assert result.results == []
        assert seen["thread"] is not threading.main_thread(), (
            "_search_by_text ran on the event-loop thread — it must be "
            "offloaded via asyncio.to_thread"
        )
        # 0.3s blocked loop would allow ~0-2 ticks; offloaded allows ~15.
        assert ticks >= 4, f"event loop stalled during text search: only {ticks} ticks"


@pytest.mark.unit
class TestEnsembleEncodeDedupe:
    """Profiles sharing an embedding model must share ONE encode per ensemble
    search — encoding the identical query per profile paid a full model
    forward for every profile even when the model was the same."""

    @pytest.mark.asyncio
    async def test_shared_model_encodes_once(self, monkeypatch):
        from types import SimpleNamespace

        from cogniverse_core.query import encoders as enc_mod

        encode_calls = []
        created_encoders = []

        def counting_encode(_query):
            encode_calls.append(1)
            return np.zeros((2, 128), dtype=np.float32)

        def fake_create_encoder(profile, model, config=None):
            created_encoders.append((profile, model))
            return SimpleNamespace(encode=counting_encode)

        agent = SearchAgent.__new__(SearchAgent)
        agent._backend_type = "vespa"
        agent.active_profile = "p_active"
        agent.query_encoder = SimpleNamespace(encode=counting_encode)
        agent.search_config = {
            "backend": {
                "profiles": {
                    "p_active": {"embedding_model": "m_active"},
                    "p_shared_1": {"embedding_model": "m_shared"},
                    "p_shared_2": {"embedding_model": "m_shared"},
                }
            }
        }
        monkeypatch.setattr(
            enc_mod.QueryEncoderFactory, "create_encoder", fake_create_encoder
        )
        searched_profiles = []

        def embedding_search(query_dict):
            # A strategy that reads embeddings encodes through the encoder
            # the leg was handed.
            searched_profiles.append(query_dict["profile"])
            query_dict["query_encoder"].encode(query_dict["query"])
            return []

        agent._get_backend = lambda: SimpleNamespace(search=embedding_search)
        agent._build_date_filter = lambda _s, _e: None

        await agent._search_ensemble(
            "q",
            tenant_id="t:t",
            profiles=["p_active", "p_shared_1", "p_shared_2"],
            modality="video",
            top_k=5,
        )

        # Two distinct encode units: the active encoder + m_shared — never
        # three. Both shared profiles still search.
        assert len(encode_calls) == 2, (
            f"expected one encode per distinct model, got {len(encode_calls)}"
        )
        # The factory picks the model from the profile; the agent names none.
        assert created_encoders == [("p_shared_1", None)]
        assert sorted(searched_profiles) == ["p_active", "p_shared_1", "p_shared_2"]

    @pytest.mark.asyncio
    async def test_a_text_only_strategy_builds_and_calls_no_encoder(self, monkeypatch):
        from types import SimpleNamespace

        from cogniverse_core.query import encoders as enc_mod

        def fail_create_encoder(*args, **kwargs):
            raise AssertionError("a text-only ensemble built a query encoder")

        agent = SearchAgent.__new__(SearchAgent)
        agent._backend_type = "vespa"
        agent.active_profile = "p_active"
        agent._query_encoder_model = None
        agent.search_config = {
            "backend": {
                "profiles": {
                    "p_active": {"embedding_model": "m_active"},
                    "p_other": {"embedding_model": "m_other"},
                }
            }
        }
        monkeypatch.setattr(
            enc_mod.QueryEncoderFactory, "create_encoder", fail_create_encoder
        )
        handed = []

        def text_search(query_dict):
            handed.append((query_dict["profile"], "query_embeddings" in query_dict))
            return []

        agent._get_backend = lambda: SimpleNamespace(search=text_search)
        agent._build_date_filter = lambda _s, _e: None

        outcome = await agent._search_ensemble(
            "q",
            tenant_id="t:t",
            profiles=["p_active", "p_other"],
            modality="video",
            top_k=5,
            ranking="bm25_only",
        )

        assert (outcome.searched, outcome.degraded) == (("p_active", "p_other"), ())
        assert sorted(handed) == [("p_active", False), ("p_other", False)]

    @pytest.mark.asyncio
    async def test_an_unbuildable_encoder_degrades_only_its_legs(self, monkeypatch):
        from types import SimpleNamespace

        from cogniverse_core.query import encoders as enc_mod

        def create_encoder(profile, model, config=None):
            if (profile, model) == ("p_other", None):
                raise ValueError("Profile 'p_other' specifies no URL")
            return SimpleNamespace(encode=lambda _q: np.zeros((2, 128)))

        agent = SearchAgent.__new__(SearchAgent)
        agent._backend_type = "vespa"
        agent.active_profile = "p_active"
        agent._query_encoder_model = None
        agent.query_encoder = SimpleNamespace(encode=lambda _q: np.zeros((2, 128)))
        agent.search_config = {
            "backend": {
                "profiles": {
                    "p_active": {"embedding_model": "m_active"},
                    "p_other": {"embedding_model": "m_other"},
                }
            }
        }
        monkeypatch.setattr(
            enc_mod.QueryEncoderFactory, "create_encoder", create_encoder
        )

        def embedding_search(query_dict):
            query_dict["query_encoder"].encode(query_dict["query"])
            return []

        agent._get_backend = lambda: SimpleNamespace(search=embedding_search)
        agent._build_date_filter = lambda _s, _e: None

        outcome = await agent._search_ensemble(
            "q",
            tenant_id="t:t",
            profiles=["p_active", "p_other"],
            modality="video",
            top_k=5,
        )

        assert outcome.searched == ("p_active",)
        assert outcome.degraded == (("p_other", "encode_failed"),)


class TestEnsembleSearchLegs:
    """A profile listing ``search_strategies`` runs one leg per rank profile;
    legs returning one result per source fuse on the source."""

    PROFILES = {
        "aud": {
            "type": "audio",
            "result_granularity": "source",
            "search_strategies": ["phased_semantic", "acoustic_similarity"],
        },
        "img": {"type": "image", "default_ranking": "float_float"},
    }

    def _agent(self, search):
        from types import SimpleNamespace

        agent = SearchAgent.__new__(SearchAgent)
        agent._backend_type = "vespa"
        agent.active_profile = "img"
        agent._query_encoder_model = None
        agent.query_encoder = SimpleNamespace(encode=lambda _q: np.zeros((2, 128)))
        agent.search_config = {"backend": {"profiles": self.PROFILES}}
        agent._get_backend = lambda: SimpleNamespace(search=search)
        agent._build_date_filter = lambda _s, _e: None
        return agent

    def test_search_legs(self):
        from cogniverse_agents.search_agent import SearchLeg, search_legs

        assert search_legs(["aud", "img"], self.PROFILES) == [
            SearchLeg("aud", "phased_semantic", "aud:phased_semantic", "source_id"),
            SearchLeg(
                "aud", "acoustic_similarity", "aud:acoustic_similarity", "source_id"
            ),
            SearchLeg("img", None, "img", "id"),
        ]

    @staticmethod
    def _hit(doc_id: str, source_id: str, score: float):
        from types import SimpleNamespace

        return SimpleNamespace(
            score=score,
            document=SimpleNamespace(id=doc_id, metadata={"source_id": source_id}),
        )

    @pytest.mark.asyncio
    async def test_each_leg_searches_its_rank_profile_and_one_source_adds_up(self):
        searched = []

        def search(query_dict):
            leg = (query_dict["profile"], query_dict["strategy"])
            searched.append(leg)
            return {
                ("aud", "phased_semantic"): [
                    self._hit("clip-a::chunk-3", "clip-a", 0.9),
                    self._hit("clip-b::chunk-1", "clip-b", 0.8),
                ],
                # The sound leg's best chunk of clip-a is another chunk.
                ("aud", "acoustic_similarity"): [
                    self._hit("clip-a::chunk-0", "clip-a", 0.7)
                ],
                ("img", None): [self._hit("img-1", "img-1", 0.5)],
            }[leg]

        outcome = await self._agent(search)._search_ensemble(
            "a dog barks",
            tenant_id="t:t",
            profiles=["aud", "img"],
            modality="video",
            top_k=10,
            rrf_k=60,
        )

        assert sorted(searched, key=str) == [
            ("aud", "acoustic_similarity"),
            ("aud", "phased_semantic"),
            ("img", None),
        ]
        assert outcome.searched == (
            "aud:phased_semantic",
            "aud:acoustic_similarity",
            "img",
        )
        assert outcome.degraded == ()
        assert [
            (r["source_id"], r["profile_ranks"], round(r["rrf_score"], 6))
            for r in outcome.results
        ] == [
            (
                "clip-a",
                {"aud:phased_semantic": 0, "aud:acoustic_similarity": 0},
                round(2 / 60, 6),
            ),
            ("img-1", {"img": 0}, round(1 / 60, 6)),
            ("clip-b", {"aud:phased_semantic": 1}, round(1 / 61, 6)),
        ]

    @pytest.mark.asyncio
    async def test_a_failing_leg_degrades_alone(self):
        def search(query_dict):
            if query_dict["strategy"] == "acoustic_similarity":
                raise RuntimeError("clap_embed refused the connection")
            return [self._hit("clip-a::chunk-3", "clip-a", 0.9)]

        outcome = await self._agent(search)._search_ensemble(
            "a dog barks",
            tenant_id="t:t",
            profiles=["aud"],
            modality="video",
            top_k=10,
        )

        assert outcome.searched == ("aud:phased_semantic",)
        assert outcome.degraded == (("aud:acoustic_similarity", "search_failed"),)
        assert [r["source_id"] for r in outcome.results] == ["clip-a"]

    def test_one_profile_with_two_legs_counts_as_an_ensemble(self):
        agent = self._agent(lambda _q: [])
        assert agent._leg_count(["aud"]) == 2
        assert agent._leg_count(["img"]) == 1
        assert agent._leg_count(["aud", "img", "unknown"]) == 4


def test_build_date_filter_rejects_bool():
    """A truthy bool is an int subclass; accepting it would coerce True into a
    1970 epoch bound (gte=1000 matches everything) instead of failing loudly on
    a nonsensical date value. (False is falsy and skipped as 'no filter'.)"""
    import pytest as _pytest

    from cogniverse_agents.search_agent import SearchAgent

    with _pytest.raises(ValueError, match="must not be a bool"):
        SearchAgent._build_date_filter(True, None)
    with _pytest.raises(ValueError, match="must not be a bool"):
        SearchAgent._build_date_filter(None, True)

    # Sane epoch-seconds value still coerces to milliseconds.
    out = SearchAgent._build_date_filter(1_700_000_000, None)
    assert out == {"creation_timestamp": {"gte": 1_700_000_000_000}}


# --- One query rewrite per search, on every path -----------------------------

_ENSEMBLE_PROFILES = ["profile1", "profile2", "profile3"]
_ORIGINAL_QUERY = "robot arm drift"
_REWRITTEN_QUERY = "industrial robot arm calibration drift compensation"
_REWRITE_FIELDS = {
    "reasoning": "The query names a mechanism; name it in full.",
    "search_strategy": "hybrid",
    "enhanced_query": _REWRITTEN_QUERY,
    "confidence": "0.95",
}


class _CountingRewriteLM:
    """A real ``dspy.LM`` that answers the rewrite once and counts its calls."""

    def __new__(cls, *args, **kwargs):
        from dspy.utils.dummies import DummyLM

        class _Counting(DummyLM):
            def __init__(self, answers, delay_s=0.0):
                super().__init__(answers)
                self.calls = 0
                self.delay_s = delay_s

            def __call__(self, *call_args, **call_kwargs):
                self.calls += 1
                if self.delay_s:
                    import time as _time

                    _time.sleep(self.delay_s)
                return super().__call__(*call_args, **call_kwargs)

        return _Counting(*args, **kwargs)


def _ensemble_search_config():
    return {
        "active_video_profile": "video_embeddinggemma2_sv_chunk_30s",
        "backend": {
            "profiles": {
                "profile1": {"embedding_model": "model_one"},
                "profile2": {"embedding_model": "model_two"},
                "profile3": {"embedding_model": "model_three"},
            }
        },
    }


def _capturing_agent(monkeypatch, captured):
    """A real SearchAgent whose legs record the query they were handed."""
    from types import SimpleNamespace

    from cogniverse_core.query import encoders as enc_mod

    agent = SearchAgent(
        deps=SearchAgentDeps(),
        schema_loader=mock_schema_loader,
        config_manager=_memory_config_manager(),
    )
    agent.search_config = _ensemble_search_config()

    def _encode(_query):
        return np.zeros((2, 128), dtype=np.float32)

    agent.query_encoder = SimpleNamespace(encode=_encode)
    monkeypatch.setattr(
        enc_mod.QueryEncoderFactory,
        "create_encoder",
        lambda *a, **k: SimpleNamespace(encode=_encode),
    )

    def _search(query_dict):
        captured[query_dict["profile"]] = query_dict["query"]
        return []

    agent._get_backend = lambda: SimpleNamespace(search=_search)

    def _search_by_text(query, **kwargs):
        captured["single_profile"] = query
        return []

    agent._search_by_text = _search_by_text
    return agent


@pytest.mark.unit
@pytest.mark.asyncio
class TestFallbacksAreRecordedForTheRequest:
    """A search that answered with less names each fallback in its request's
    collection (``request_degradation``)."""

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    async def test_a_failed_ensemble_leg_is_recorded_with_its_profile(
        self,
        mock_get_config,
        mock_registry,
        mock_encoder_factory,
        monkeypatch,
    ):
        from cogniverse_foundation.telemetry.request_degradation import (
            Degradation,
            collecting_degradations,
        )

        mock_get_config.return_value = _ensemble_search_config()
        mock_registry.return_value.get_search_backend.return_value = Mock()
        mock_encoder_factory.create_encoder.return_value = Mock()
        captured: dict = {}
        agent = _capturing_agent(monkeypatch, captured)

        def _search(query_dict):
            if query_dict["profile"] == "profile2":
                raise RuntimeError("profile2 backend down")
            captured[query_dict["profile"]] = query_dict["query"]
            return []

        from types import SimpleNamespace

        agent._get_backend = lambda: SimpleNamespace(search=_search)

        with (
            dspy.context(lm=_CountingRewriteLM([dict(_REWRITE_FIELDS)])),
            collecting_degradations() as collected,
        ):
            output = await agent._process_impl(
                SearchInput(
                    query=_ORIGINAL_QUERY,
                    tenant_id="acme:acme",
                    profiles=list(_ENSEMBLE_PROFILES),
                    top_k=10,
                )
            )

        assert output.degraded_profiles == [
            {"profile": "profile2", "reason": "search_failed"}
        ]
        assert collected == [Degradation("profile_search_failed", "profile2")]

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    async def test_a_failed_rlm_synthesis_is_recorded(
        self,
        mock_get_config,
        mock_registry,
        mock_encoder_factory,
        monkeypatch,
    ):
        from cogniverse_core.agents.rlm_options import RLMOptions
        from cogniverse_foundation.telemetry.request_degradation import (
            Degradation,
            collecting_degradations,
        )

        mock_get_config.return_value = _ensemble_search_config()
        mock_registry.return_value.get_search_backend.return_value = Mock()
        mock_encoder_factory.create_encoder.return_value = Mock()
        agent = _capturing_agent(monkeypatch, {})

        def _failing_rlm(**kwargs):
            raise RuntimeError("rlm sandbox gone")

        agent.process_with_rlm = _failing_rlm

        with (
            dspy.context(lm=_CountingRewriteLM([dict(_REWRITE_FIELDS)])),
            collecting_degradations() as collected,
        ):
            output = await agent._process_impl(
                SearchInput(
                    query=_ORIGINAL_QUERY,
                    tenant_id="acme:acme",
                    profiles=["profile1"],
                    top_k=10,
                    rlm=RLMOptions(enabled=True),
                )
            )

        assert output.rlm_telemetry == {
            "rlm_enabled": False,
            "rlm_attempted": True,
            "rlm_error": "rlm sandbox gone",
        }
        assert collected == [
            Degradation("rlm_synthesis_failed", "RuntimeError: rlm sandbox gone")
        ]


@pytest.mark.unit
@pytest.mark.asyncio
class TestQueryRewriteRunsOnceForEveryLeg:
    """The rewrite is one LM round trip per search, shared by every leg.

    The ensemble path used to skip the rewrite the single-profile path ran, so
    the same question was answered against a different query depending only on
    how many profiles the tenant serves.
    """

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    async def test_three_legs_all_search_the_one_rewritten_query(
        self,
        mock_get_config,
        mock_registry,
        mock_encoder_factory,
        monkeypatch,
    ):
        mock_get_config.return_value = _ensemble_search_config()
        mock_registry.return_value.get_search_backend.return_value = Mock()
        mock_encoder_factory.create_encoder.return_value = Mock()
        captured: dict = {}
        agent = _capturing_agent(monkeypatch, captured)
        lm = _CountingRewriteLM([dict(_REWRITE_FIELDS)])

        with dspy.context(lm=lm):
            output = await agent._process_impl(
                SearchInput(
                    query=_ORIGINAL_QUERY,
                    tenant_id="acme:acme",
                    profiles=list(_ENSEMBLE_PROFILES),
                    top_k=10,
                )
            )

        assert captured == {name: _REWRITTEN_QUERY for name in _ENSEMBLE_PROFILES}
        assert lm.calls == 1, (
            "one rewrite per search — the rewritten query fans out to the legs"
        )
        assert output.search_mode == "ensemble"
        assert output.enhanced_query == _REWRITTEN_QUERY
        assert output.degraded_query_rewrite is None

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    async def test_single_profile_searches_the_same_rewritten_query(
        self,
        mock_get_config,
        mock_registry,
        mock_encoder_factory,
        monkeypatch,
    ):
        mock_get_config.return_value = _ensemble_search_config()
        mock_registry.return_value.get_search_backend.return_value = Mock()
        mock_encoder_factory.create_encoder.return_value = Mock()
        captured: dict = {}
        agent = _capturing_agent(monkeypatch, captured)
        lm = _CountingRewriteLM([dict(_REWRITE_FIELDS)])

        with dspy.context(lm=lm):
            output = await agent._process_impl(
                SearchInput(
                    query=_ORIGINAL_QUERY,
                    tenant_id="acme:acme",
                    profiles=["profile1"],
                    top_k=10,
                )
            )

        assert captured == {"single_profile": _REWRITTEN_QUERY}
        assert lm.calls == 1
        assert output.search_mode == "single_profile"
        assert output.enhanced_query == _REWRITTEN_QUERY
        assert output.degraded_query_rewrite is None

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    async def test_an_upstream_rewrite_is_used_without_a_second_round_trip(
        self,
        mock_get_config,
        mock_registry,
        mock_encoder_factory,
        monkeypatch,
    ):
        mock_get_config.return_value = _ensemble_search_config()
        mock_registry.return_value.get_search_backend.return_value = Mock()
        mock_encoder_factory.create_encoder.return_value = Mock()
        captured: dict = {}
        agent = _capturing_agent(monkeypatch, captured)
        lm = _CountingRewriteLM([dict(_REWRITE_FIELDS)])

        with dspy.context(lm=lm):
            output = await agent._process_impl(
                SearchInput(
                    query=_ORIGINAL_QUERY,
                    tenant_id="acme:acme",
                    profiles=list(_ENSEMBLE_PROFILES),
                    enhanced_query="orchestrator rewrite",
                    top_k=10,
                )
            )

        assert captured == {name: "orchestrator rewrite" for name in _ENSEMBLE_PROFILES}
        assert lm.calls == 0
        assert output.enhanced_query == "orchestrator rewrite"
        assert output.degraded_query_rewrite is None


@pytest.mark.unit
@pytest.mark.asyncio
class TestQueryRewriteDegradesToTheOriginalQuery:
    """A rewrite that fails or overruns its budget still searches, and says so."""

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    async def test_a_failing_lm_searches_the_original_query_and_names_it(
        self,
        mock_get_config,
        mock_registry,
        mock_encoder_factory,
        monkeypatch,
    ):
        from cogniverse_agents.search_agent import QUERY_REWRITE_FAILED

        mock_get_config.return_value = _ensemble_search_config()
        mock_registry.return_value.get_search_backend.return_value = Mock()
        mock_encoder_factory.create_encoder.return_value = Mock()
        captured: dict = {}
        agent = _capturing_agent(monkeypatch, captured)

        class _FailingLM(dspy.LM):
            def __call__(self, *args, **kwargs):
                raise ConnectionError("rewrite LM unreachable")

        with dspy.context(lm=_FailingLM("openai/unreachable", api_key="x")):
            output = await agent._process_impl(
                SearchInput(
                    query=_ORIGINAL_QUERY,
                    tenant_id="acme:acme",
                    profiles=list(_ENSEMBLE_PROFILES),
                    top_k=10,
                )
            )

        assert captured == {name: _ORIGINAL_QUERY for name in _ENSEMBLE_PROFILES}
        assert output.degraded_query_rewrite == QUERY_REWRITE_FAILED
        assert output.enhanced_query is None
        assert output.search_mode == "ensemble"

    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    async def test_a_rewrite_past_its_budget_searches_the_original_query(
        self,
        mock_get_config,
        mock_registry,
        mock_encoder_factory,
        monkeypatch,
    ):
        import time

        from cogniverse_agents.search_agent import QUERY_REWRITE_TIMED_OUT

        mock_get_config.return_value = _ensemble_search_config()
        mock_registry.return_value.get_search_backend.return_value = Mock()
        mock_encoder_factory.create_encoder.return_value = Mock()
        captured: dict = {}
        agent = _capturing_agent(monkeypatch, captured)
        lm = _CountingRewriteLM([dict(_REWRITE_FIELDS)], delay_s=5.0)

        started = time.perf_counter()
        with dspy.context(lm=lm):
            output = await agent._process_impl(
                SearchInput(
                    query=_ORIGINAL_QUERY,
                    tenant_id="acme:acme",
                    profiles=list(_ENSEMBLE_PROFILES),
                    top_k=10,
                    query_rewrite_timeout_s=0.5,
                )
            )
        elapsed = time.perf_counter() - started

        assert captured == {name: _ORIGINAL_QUERY for name in _ENSEMBLE_PROFILES}
        assert output.degraded_query_rewrite == QUERY_REWRITE_TIMED_OUT
        assert output.enhanced_query is None
        assert 0.5 <= elapsed < 2.0, (
            f"a 0.5s rewrite budget against a 5s LM returned in {elapsed:.2f}s"
        )


@pytest.mark.unit
class TestSearchAgentResolvesItsTenantsProfiles:
    """A profile a tenant defined for itself is resolved from that tenant's
    config; the system tenant's config does not carry it."""

    def _config_manager_with_tenant_profile(self):
        from cogniverse_foundation.config.unified_config import BackendProfileConfig

        config_manager = _memory_config_manager()
        config_manager.add_backend_profile(
            BackendProfileConfig(
                profile_name="acme_frames",
                type="video",
                schema_name="video_embeddinggemma2_sv_chunk_30s",
                embedding_model="acme/frame-encoder",
                model_loader="embeddinggemma2",
            ),
            tenant_id="acme:acme",
        )
        return config_manager

    def test_the_tenant_profile_builds_its_encoder(self):
        config_manager = self._config_manager_with_tenant_profile()
        with patch(
            "cogniverse_core.query.encoders.QueryEncoderFactory.create_encoder"
        ) as create_encoder:
            agent = SearchAgent(
                deps=SearchAgentDeps(profile="acme_frames", tenant_id="acme:acme"),
                schema_loader=mock_schema_loader,
                config_manager=config_manager,
            )
            # Construction builds nothing; the first use builds the encoder.
            assert create_encoder.call_args_list == []
            assert agent.query_encoder is create_encoder.return_value

        # The factory resolves the query model from the tenant's profile.
        [call] = create_encoder.call_args_list
        assert call.args[:2] == ("acme_frames", None)
        assert call.kwargs["config"] is agent.search_config
        assert agent.search_config.tenant_id == "acme:acme"
        assert agent.active_profile == "acme_frames"

    def test_an_unnamed_profile_resolves_the_tenants_default_selection(self):
        """With no profile named, the agent takes the tenant default through
        the one resolver upload, search and the dispatcher share:
        ``backend.default_profiles.video.profile`` before
        ``active_video_profile``, which still names the shipped profile."""
        config_manager = self._config_manager_with_tenant_profile()
        backend = config_manager.get_backend_config("acme:acme")
        backend.default_profiles = {"video": {"profile": "acme_frames"}}
        config_manager.set_backend_config(backend, tenant_id="acme:acme")
        with patch(
            "cogniverse_core.query.encoders.QueryEncoderFactory.create_encoder"
        ) as create_encoder:
            agent = SearchAgent(
                deps=SearchAgentDeps(tenant_id="acme:acme"),
                schema_loader=mock_schema_loader,
                config_manager=config_manager,
            )
            assert agent.query_encoder is create_encoder.return_value

        assert agent.search_config.get("active_video_profile") != "acme_frames"
        assert agent.active_profile == "acme_frames"
        [call] = create_encoder.call_args_list
        assert call.args[:2] == ("acme_frames", None)

    def test_a_tenant_with_no_default_profile_is_refused(self, tmp_path, monkeypatch):
        """No named profile and no configured default is an error, not a
        hardcoded profile name the tenant never configured."""
        import json

        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps({"backend": {"profiles": {}}}))
        monkeypatch.setenv("COGNIVERSE_CONFIG", str(config_path))
        with patch(
            "cogniverse_core.query.encoders.QueryEncoderFactory.create_encoder"
        ) as create_encoder:
            with pytest.raises(
                ValueError,
                match=r"^No profile specified on the request and tenant "
                r"'acme:acme' has no configured default video profile\.$",
            ):
                SearchAgent(
                    deps=SearchAgentDeps(tenant_id="acme:acme"),
                    schema_loader=mock_schema_loader,
                    config_manager=_memory_config_manager(),
                )
        assert create_encoder.call_args_list == []

    @pytest.mark.asyncio
    async def test_the_standalone_process_takes_the_selected_default(self, monkeypatch):
        """The search-agent process entrypoint names no profile, so its agent
        takes the system tenant's selected default through the same resolver."""
        from cogniverse_agents import search_agent as search_agent_module
        from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
        from cogniverse_foundation.config.unified_config import BackendProfileConfig

        config_manager = _memory_config_manager()
        config_manager.add_backend_profile(
            BackendProfileConfig(
                profile_name="system_frames",
                type="video",
                schema_name="video_embeddinggemma2_sv_chunk_30s",
                embedding_model="acme/frame-encoder",
                model_loader="embeddinggemma2",
            ),
            tenant_id=SYSTEM_TENANT_ID,
        )
        backend = config_manager.get_backend_config(SYSTEM_TENANT_ID)
        backend.default_profiles = {"video": {"profile": "system_frames"}}
        config_manager.set_backend_config(backend, tenant_id=SYSTEM_TENANT_ID)
        monkeypatch.setenv("BACKEND_URL", "http://localhost")
        monkeypatch.setattr(
            "cogniverse_foundation.config.utils.create_default_config_manager",
            lambda: config_manager,
        )
        monkeypatch.setattr(search_agent_module, "search_agent", None)
        with patch(
            "cogniverse_core.query.encoders.QueryEncoderFactory.create_encoder"
        ) as create_encoder:
            async with search_agent_module.lifespan(search_agent_module.app):
                agent = search_agent_module.search_agent
                assert create_encoder.call_args_list == []
                assert agent.query_encoder is create_encoder.return_value

        assert agent.active_profile == "system_frames"
        [call] = create_encoder.call_args_list
        assert call.args[:2] == ("system_frames", None)

    @pytest.mark.asyncio
    async def test_the_standalone_process_refuses_without_a_default(
        self, tmp_path, monkeypatch
    ):
        import json

        from cogniverse_agents import search_agent as search_agent_module

        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps({"backend": {"profiles": {}}}))
        monkeypatch.setenv("COGNIVERSE_CONFIG", str(config_path))
        monkeypatch.setenv("BACKEND_URL", "http://localhost")
        config_manager = _memory_config_manager()
        monkeypatch.setattr(
            "cogniverse_foundation.config.utils.create_default_config_manager",
            lambda: config_manager,
        )
        monkeypatch.setattr(search_agent_module, "search_agent", None)
        with patch(
            "cogniverse_core.query.encoders.QueryEncoderFactory.create_encoder"
        ) as create_encoder:
            with pytest.raises(
                ValueError,
                match=r"^No profile specified on the request and tenant "
                r"'__system__' has no configured default video profile\.$",
            ):
                async with search_agent_module.lifespan(search_agent_module.app):
                    pass

        assert search_agent_module.search_agent is None
        assert create_encoder.call_args_list == []

    def test_the_process_profile_argument_names_the_agent_profile(
        self, tmp_path, monkeypatch
    ):
        """``--profile`` reaches the agent; without a tenant default that is
        the only way the process starts at all."""
        import asyncio
        import json

        from cogniverse_agents import search_agent as search_agent_module

        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps({"backend": {"profiles": {}}}))
        monkeypatch.setenv("COGNIVERSE_CONFIG", str(config_path))
        monkeypatch.setenv("BACKEND_URL", "http://localhost")
        config_manager = _memory_config_manager()
        monkeypatch.setattr(
            "cogniverse_foundation.config.utils.create_default_config_manager",
            lambda: config_manager,
        )
        monkeypatch.setattr(search_agent_module, "search_agent", None)
        served = {}

        def serve(app, **kwargs):
            async def start():
                async with search_agent_module.lifespan(app):
                    served["profile"] = search_agent_module.search_agent.active_profile
                    search_agent_module.search_agent.query_encoder

            asyncio.run(start())
            served["kwargs"] = kwargs

        monkeypatch.setattr(search_agent_module.uvicorn, "run", serve)
        # main() records the argument on the shared app; undo it afterwards.
        monkeypatch.setattr(
            search_agent_module.app.state, "profile", None, raising=False
        )
        with patch(
            "cogniverse_core.query.encoders.QueryEncoderFactory.create_encoder"
        ) as create_encoder:
            search_agent_module.main(["--profile", "explicit_frames", "--port", "8123"])

        assert served == {
            "profile": "explicit_frames",
            "kwargs": {"host": "0.0.0.0", "port": 8123, "reload": False},
        }
        [call] = create_encoder.call_args_list
        assert call.args[0] == "explicit_frames"

    def test_an_acoustic_profile_queries_its_semantic_model(self):
        """A ColBERT profile carrying a second, acoustic embedding is queried
        through its semantic model; its embedding_model is the acoustic one."""
        import json
        from pathlib import Path

        from cogniverse_core.query.encoders import QueryEncoderFactory
        from cogniverse_foundation.config.unified_config import (
            BackendProfileConfig,
            SystemConfig,
        )

        shipped = json.loads(
            (
                Path(__file__).resolve().parents[3] / "configs" / "config.json"
            ).read_text()
        )["backend"]["profiles"]["audio_clap_semantic"]
        config_manager = _memory_config_manager()
        config_manager.set_system_config(
            SystemConfig(
                inference_service_urls={"colbert_pylate": "http://pylate.test:8000"}
            )
        )
        config_manager.add_backend_profile(
            BackendProfileConfig.from_dict("acme_audio", shipped),
            tenant_id="acme:acme",
        )
        built = []
        with patch.object(
            QueryEncoderFactory,
            "_create_encoder_instance",
            side_effect=lambda model_name, profile, *_: (
                built.append((model_name, profile)) or Mock()
            ),
        ):
            QueryEncoderFactory._encoder_cache.clear()
            agent = SearchAgent(
                deps=SearchAgentDeps(profile="acme_audio", tenant_id="acme:acme"),
                schema_loader=mock_schema_loader,
                config_manager=config_manager,
            )
            assert built == []
            agent.query_encoder
            QueryEncoderFactory._encoder_cache.clear()

        assert (shipped["embedding_model"], shipped["semantic_model"]) == (
            "laion/clap-htsat-unfused",
            "lightonai/LateOn",
        )
        assert built == [("lightonai/LateOn", "acme_audio")]

    @pytest.mark.asyncio
    async def test_an_ensemble_over_a_profile_the_tenant_lacks_is_refused(self):
        """A system-tenant agent asked to search a tenant's own profile
        refuses before any leg runs, instead of encoding that profile's query
        with its active profile's encoder."""
        from types import SimpleNamespace

        config_manager = self._config_manager_with_tenant_profile()
        agent = SearchAgent(
            deps=SearchAgentDeps(profile="video_embeddinggemma2_sv_chunk_30s"),
            schema_loader=mock_schema_loader,
            config_manager=config_manager,
        )
        searched = []
        agent._get_backend = lambda: SimpleNamespace(
            search=lambda query_dict: searched.append(query_dict["profile"]) or []
        )

        with pytest.raises(ValueError) as caught:
            await agent._search_ensemble(
                "robots",
                tenant_id="acme:acme",
                profiles=["video_embeddinggemma2_sv_chunk_30s", "acme_frames"],
                modality="video",
                top_k=5,
            )

        assert str(caught.value) == (
            "Profile 'acme_frames' is not configured for tenant '__system__', "
            "the tenant this search agent was built for"
        )
        assert searched == []

    def test_a_multi_query_fusion_on_a_profile_the_tenant_lacks_is_refused(self):
        """Fusing variants reads the active profile's fusion field from the
        tenant's profiles; a profile the tenant lacks refuses before any
        variant is searched."""
        from types import SimpleNamespace

        config_manager = self._config_manager_with_tenant_profile()
        agent = SearchAgent(
            deps=SearchAgentDeps(profile="acme_frames"),
            schema_loader=mock_schema_loader,
            config_manager=config_manager,
        )
        searched = []
        agent._get_backend = lambda: SimpleNamespace(
            search=lambda query_dict: searched.append(query_dict["query"]) or []
        )

        with pytest.raises(ValueError) as caught:
            agent._search_multi_query_fusion(
                query_variants=[
                    {"name": "v1", "query": "robots"},
                    {"name": "v2", "query": "robot football"},
                ],
                recorded_query="robots",
                tenant_id="acme:acme",
                modality="video",
                top_k=5,
                rrf_k=60,
                ranking_strategy=None,
            )

        assert str(caught.value) == (
            "Profile 'acme_frames' is not configured for tenant '__system__', "
            "the tenant this search agent was built for"
        )
        assert searched == []

    def test_without_the_tenant_the_profile_is_unknown(self):
        config_manager = self._config_manager_with_tenant_profile()
        agent = SearchAgent(
            deps=SearchAgentDeps(profile="acme_frames"),
            schema_loader=mock_schema_loader,
            config_manager=config_manager,
        )
        with pytest.raises(EncoderNotConfiguredError) as caught:
            agent.query_encoder
        assert str(caught.value).startswith(
            "Profile 'acme_frames' declares a query encoder that could not be "
            "built: ValueError: Unknown profile: acme_frames. Available profiles: ["
        )


@pytest.mark.unit
class TestLazyQueryEncoder:
    """The agent builds its encoder once, on first use, whatever the race."""

    def test_concurrent_first_uses_build_one_encoder(self, monkeypatch):
        import threading
        import time
        from types import SimpleNamespace

        from cogniverse_core.query import encoders as enc_mod

        builds = []

        def slow_create_encoder(profile, model, config=None):
            builds.append((profile, model))
            time.sleep(0.05)
            return SimpleNamespace(encode=lambda _q: np.zeros((1, 4)))

        monkeypatch.setattr(
            enc_mod.QueryEncoderFactory, "create_encoder", slow_create_encoder
        )
        agent = SearchAgent.__new__(SearchAgent)
        agent.active_profile = "p_active"
        agent._query_encoder_model = None
        agent.search_config = {"backend": {"profiles": {}}}

        workers = 8
        barrier = threading.Barrier(workers)
        seen: list = [None] * workers

        def first_use(index: int) -> None:
            barrier.wait()
            seen[index] = agent.query_encoder

        threads = [
            threading.Thread(target=first_use, args=(i,)) for i in range(workers)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)

        assert builds == [("p_active", None)]
        assert all(encoder is seen[0] for encoder in seen)
        assert agent.content_processor.query_encoder is seen[0]


@pytest.mark.unit
@pytest.mark.asyncio
class TestEnsembleLegsSearchUnderTheRequestFilters:
    @patch("cogniverse_core.query.encoders.QueryEncoderFactory")
    @patch("cogniverse_agents.search_agent.get_backend_registry")
    @patch("cogniverse_foundation.config.utils.get_config")
    async def test_every_leg_searches_under_the_dates_and_field_filters(
        self,
        mock_get_config,
        mock_registry,
        mock_encoder_factory,
        monkeypatch,
    ):
        from types import SimpleNamespace

        mock_get_config.return_value = _ensemble_search_config()
        mock_registry.return_value.get_search_backend.return_value = Mock()
        mock_encoder_factory.create_encoder.return_value = Mock()
        agent = _capturing_agent(monkeypatch, {})
        held_by_leg: dict = {}

        def search(query_dict):
            held_by_leg[query_dict["profile"]] = query_dict["filters"]
            return []

        agent._get_backend = lambda: SimpleNamespace(search=search)

        output = await agent._process_impl(
            SearchInput(
                query=_ORIGINAL_QUERY,
                tenant_id="acme:acme",
                profiles=list(_ENSEMBLE_PROFILES),
                top_k=10,
                rewrite_query=False,
                start_date="2024-01-01",
                filters={"origin": "saved"},
            )
        )

        assert output.search_mode == "ensemble"
        assert held_by_leg == {
            name: {"creation_timestamp": {"gte": 1704067200000}, "origin": "saved"}
            for name in _ENSEMBLE_PROFILES
        }
