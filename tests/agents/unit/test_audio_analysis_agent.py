"""
Unit tests for Audio Analysis Agent

Tests audio transcription with Whisper, audio search, and Vespa integration.
"""

import asyncio
import io
import json
import logging
import re
import threading
import wave
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, PropertyMock, call, patch

import numpy as np
import pytest
import requests

from cogniverse_agents.audio_analysis_agent import (
    AudioAnalysisAgent,
    AudioAnalysisDeps,
    AudioResult,
    TranscriptionResult,
    _parse_remote_transcription,
)
from cogniverse_core.common.models.voice_detection import VoiceDetectionError
from cogniverse_core.common.models.whisper_transcription import (
    TRANSCRIBE_ATTEMPTS,
    EmptyTranscriptError,
    loudest_frame_dbfs,
    pcm16_wav_samples,
)
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from tests.utils.voice_detection_http import ScriptedVoiceDetector

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


def _in_memory_config_manager():
    """A real ConfigManager over an in-memory store — what the runtime injects
    through ``AudioAnalysisDeps.config_manager``."""
    from cogniverse_foundation.config.manager import ConfigManager
    from tests.utils.memory_store import InMemoryConfigStore

    store = InMemoryConfigStore()
    store.initialize()
    return ConfigManager(store=store)


@contextmanager
def _transcription_server(
    response: object | Callable[[bytes], object],
    *,
    raw_body: bytes | None = None,
    arrival_barrier: threading.Barrier | None = None,
    release_response: threading.Event | None = None,
) -> Iterator[tuple[str, list[dict[str, object]]]]:
    captured_requests: list[dict[str, object]] = []
    request_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            content_length = int(self.headers["Content-Length"])
            request_body = self.rfile.read(content_length)
            with request_lock:
                captured_requests.append(
                    {
                        "path": self.path,
                        "authorization": self.headers.get("Authorization"),
                        "content_type": self.headers.get("Content-Type"),
                        "body": request_body,
                    }
                )
            if arrival_barrier is not None:
                arrival_barrier.wait(timeout=5)
            if release_response is not None:
                assert release_response.wait(timeout=5)

            if raw_body is not None:
                response_body = raw_body
            else:
                payload = response(request_body) if callable(response) else response
                response_body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response_body)))
            self.end_headers()
            try:
                self.wfile.write(response_body)
            except BrokenPipeError:
                pass

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}", captured_requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _write_tone(
    path, seconds: float = 1.0, frequency: float = 440.0, quiet_from: int | None = None
) -> bytes:
    """Write a sound-bearing 16 kHz mono PCM16 WAV and return its bytes.

    The sidecar path re-encodes exactly this format, so a clip of at most
    30 s is sent byte for byte. ``quiet_from`` silences one 0.1 s window,
    which is where a longer clip is cut.
    """
    t = np.arange(round(seconds * 16000)) / 16000
    samples = (3000 * np.sin(2 * np.pi * frequency * t)).astype(np.int16)
    if quiet_from is not None:
        samples[quiet_from : quiet_from + 1600] = 0
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16000)
        writer.writeframes(samples.tobytes())
    return path.read_bytes()


class _Detector:
    """The module's voice detector: a real HTTP server hearing clear speech in
    every chunk unless a test sets ``heard`` or ``fail_status``."""

    running: ScriptedVoiceDetector


@pytest.fixture(scope="module", autouse=True)
def _voice_detector_server():
    with ScriptedVoiceDetector() as running:
        _Detector.running = running
        yield


@pytest.fixture(autouse=True)
def voice_detector(_voice_detector_server) -> Iterator[ScriptedVoiceDetector]:
    running = _Detector.running
    running.requests.clear()
    yield running
    running.heard = lambda samples: "speech"
    running.fail_status = None


def _agent_for_remote_transcription(base_url: str, authorization: str):
    return AudioAnalysisAgent(
        deps=AudioAnalysisDeps(
            audio_profile="audio_clap_semantic",
            audio_schema="audio_content",
            acoustic_service="clap_embed",
            tenant_id="test_tenant",
            whisper_endpoint=base_url,
            whisper_headers={"Authorization": authorization},
            voice_endpoint=_Detector.running.url,
            config_manager=_in_memory_config_manager(),
        )
    )


def _audio_search_hit(
    *,
    audio_id: str = "audio_001",
    source_url: str = "http://example.com/audio1.mp3",
    title: str = "Test Podcast",
    transcript: str = "This is a test podcast about AI",
    duration: float = 300.0,
    score: float = 0.91,
    speaker_labels: list[str] | None = None,
    detected_events: list[str] | None = None,
    language: str = "en",
):
    metadata = {
        "audio_id": audio_id,
        "source_url": source_url,
        "audio_title": title,
        "audio_transcript": transcript,
        "audio_duration": duration,
        "speaker_labels": speaker_labels if speaker_labels is not None else [],
        "detected_events": detected_events if detected_events is not None else [],
        "audio_language": language,
    }
    document = SimpleNamespace(id=audio_id, text_content=None, metadata=metadata)
    return SimpleNamespace(document=document, score=score)


class TestAudioAnalysisAgent:
    """Unit tests for AudioAnalysisAgent"""

    def setup_method(self):
        """Set up test fixtures"""
        self._schema_backend = MagicMock()
        self._schema_backend.schema_exists = MagicMock(return_value=True)
        self._config_manager = _in_memory_config_manager()
        self._schema_loader = FilesystemSchemaLoader(Path("configs/schemas"))
        self._schema_backend_patch = patch.object(
            BackendRegistry,
            "get_metadata_backend",
            return_value=self._schema_backend,
        )
        self._resolve_metadata_backend = self._schema_backend_patch.start()
        self.agent = AudioAnalysisAgent(
            deps=AudioAnalysisDeps(
                audio_profile="audio_clap_semantic",
                audio_schema="audio_content",
                acoustic_service="clap_embed",
                tenant_id="test_tenant",
                vespa_endpoint="http://localhost:8080",
                whisper_model_size="base",
                config_manager=self._config_manager,
                schema_loader=self._schema_loader,
            ),
            port=8006,
        )

    def teardown_method(self):
        self._schema_backend_patch.stop()

    def test_initialization(self):
        """Test agent initialization"""
        assert self.agent is not None
        assert self.agent._audio_transcriber is None  # Lazy loaded
        assert self.agent._whisper_model_size == "base"
        assert self.agent._vespa_endpoint == "http://localhost:8080"

    def test_whisper_headers_reject_non_bearer_credentials(self):
        with pytest.raises(ValueError, match="whisper_headers.*Authorization"):
            AudioAnalysisDeps(
                audio_profile="audio_clap_semantic",
                audio_schema="audio_content",
                acoustic_service="clap_embed",
                tenant_id="test_tenant",
                whisper_endpoint="https://whisper.internal.example.com",
                whisper_headers={"Modal-Key": "wrong-auth-scheme"},
                config_manager=_in_memory_config_manager(),
            )

    def test_whisper_headers_require_endpoint(self):
        with pytest.raises(
            ValueError, match="whisper_headers requires whisper_endpoint"
        ):
            AudioAnalysisDeps(
                audio_profile="audio_clap_semantic",
                audio_schema="audio_content",
                acoustic_service="clap_embed",
                tenant_id="test_tenant",
                whisper_headers={"Authorization": "Bearer custom-whisper-key"},
                config_manager=_in_memory_config_manager(),
            )

    def test_custom_whisper_endpoint_accepts_one_canonical_mapping(self):
        agent = AudioAnalysisAgent(
            deps=AudioAnalysisDeps(
                audio_profile="audio_clap_semantic",
                audio_schema="audio_content",
                acoustic_service="clap_embed",
                tenant_id="test_tenant",
                whisper_endpoint="https://whisper.internal.example.com",
                whisper_headers={"Authorization": "Bearer custom-whisper-key"},
                voice_endpoint="http://clap-embed.internal.example.com:8080",
                config_manager=_in_memory_config_manager(),
            )
        )

        assert agent._whisper_headers == {"Authorization": "Bearer custom-whisper-key"}
        assert (agent._voice_endpoint, dict(agent._voice_headers)) == (
            "http://clap-embed.internal.example.com:8080",
            {},
        )
        with pytest.raises(TypeError):
            agent._whisper_headers["Authorization"] = "Bearer replacement"

    def test_modal_whisper_credentials_are_resolved_once_across_revalidation(
        self, monkeypatch
    ):
        initial_token = "initial-modal-whisper-key"
        monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", initial_token)
        deps = AudioAnalysisDeps(
            audio_profile="audio_clap_semantic",
            audio_schema="audio_content",
            acoustic_service="clap_embed",
            tenant_id="test_tenant",
            whisper_endpoint="https://whisper.modal.run",
            voice_endpoint="https://clap-embed.modal.run",
            config_manager=_in_memory_config_manager(),
        )

        monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", "rotated-modal-whisper-key")
        revalidated = AudioAnalysisDeps.model_validate(deps)
        agent = AudioAnalysisAgent(deps=revalidated)

        assert revalidated is deps
        assert deps.whisper_headers == {}
        assert agent._whisper_headers == {"Authorization": f"Bearer {initial_token}"}
        assert agent._voice_headers == {"Authorization": f"Bearer {initial_token}"}
        with pytest.raises(TypeError):
            agent._voice_headers["Authorization"] = "Bearer replacement"

    @pytest.mark.parametrize(
        "endpoints, message",
        [
            (
                {"whisper_endpoint": "http://whisper.internal:8000"},
                "whisper_endpoint requires voice_endpoint",
            ),
            (
                {"voice_endpoint": "http://clap-embed.internal:8080"},
                "voice_endpoint requires whisper_endpoint",
            ),
        ],
    )
    def test_transcription_and_voice_endpoints_are_set_together(
        self, endpoints, message
    ):
        with pytest.raises(ValueError) as refused:
            AudioAnalysisDeps(
                tenant_id="test_tenant",
                audio_profile="audio_clap_semantic",
                audio_schema="audio_content",
                acoustic_service="clap_embed",
                config_manager=_in_memory_config_manager(),
                **endpoints,
            )

        assert [error["msg"] for error in refused.value.errors()] == [
            f"Value error, {message}"
        ]

    def test_a_modal_voice_endpoint_requires_the_environment_credential(
        self, monkeypatch
    ):
        monkeypatch.delenv("COGNIVERSE_INFERENCE_API_KEY", raising=False)

        with pytest.raises(
            RuntimeError,
            match="Modal inference endpoint requires COGNIVERSE_INFERENCE_API_KEY",
        ):
            AudioAnalysisDeps(
                audio_profile="audio_clap_semantic",
                audio_schema="audio_content",
                acoustic_service="clap_embed",
                tenant_id="test_tenant",
                whisper_endpoint="http://whisper.internal:8000",
                voice_endpoint="https://clap-embed.modal.run",
                config_manager=_in_memory_config_manager(),
            )

    @pytest.mark.parametrize(
        "headers",
        [{"Authorization": "Bearer caller-specific-key"}, {}],
    )
    def test_modal_whisper_endpoint_rejects_dependency_headers(
        self, monkeypatch, headers
    ):
        monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", "shared-production-key")

        with pytest.raises(ValueError, match="whisper_headers.*Modal"):
            AudioAnalysisDeps(
                audio_profile="audio_clap_semantic",
                audio_schema="audio_content",
                acoustic_service="clap_embed",
                tenant_id="test_tenant",
                whisper_endpoint="https://whisper.modal.run",
                whisper_headers=headers,
                config_manager=_in_memory_config_manager(),
            )

    @patch("requests.post")
    def test_modal_whisper_endpoint_requires_https_before_request(
        self, mock_post, monkeypatch
    ):
        monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", "shared-production-key")

        with pytest.raises(ValueError, match="Modal inference endpoints require HTTPS"):
            AudioAnalysisDeps(
                audio_profile="audio_clap_semantic",
                audio_schema="audio_content",
                acoustic_service="clap_embed",
                tenant_id="test_tenant",
                whisper_endpoint="http://whisper.modal.run",
                config_manager=_in_memory_config_manager(),
            )

        mock_post.assert_not_called()

    @patch("requests.post")
    def test_modal_whisper_endpoint_requires_environment_credential_before_request(
        self, mock_post, monkeypatch
    ):
        monkeypatch.delenv("COGNIVERSE_INFERENCE_API_KEY", raising=False)

        with pytest.raises(
            RuntimeError,
            match="Modal inference endpoint requires COGNIVERSE_INFERENCE_API_KEY",
        ):
            AudioAnalysisDeps(
                audio_profile="audio_clap_semantic",
                audio_schema="audio_content",
                acoustic_service="clap_embed",
                tenant_id="test_tenant",
                whisper_endpoint="https://whisper.modal.run",
                config_manager=_in_memory_config_manager(),
            )

        mock_post.assert_not_called()

    @patch("requests.post")
    def test_modal_whisper_endpoint_rejects_blank_credential_before_request(
        self, mock_post, monkeypatch
    ):
        monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", "   ")

        with pytest.raises(
            RuntimeError,
            match="Modal inference endpoint requires COGNIVERSE_INFERENCE_API_KEY",
        ):
            AudioAnalysisDeps(
                audio_profile="audio_clap_semantic",
                audio_schema="audio_content",
                acoustic_service="clap_embed",
                tenant_id="test_tenant",
                whisper_endpoint="https://whisper.modal.run",
                config_manager=_in_memory_config_manager(),
            )

        mock_post.assert_not_called()

    def test_acoustic_headers_reject_non_bearer_credentials(self):
        with pytest.raises(ValueError, match="acoustic_headers.*Authorization"):
            AudioAnalysisDeps(
                audio_profile="audio_clap_semantic",
                audio_schema="audio_content",
                acoustic_service="clap_embed",
                tenant_id="test_tenant",
                acoustic_endpoint="https://clap.modal.run",
                acoustic_headers={"Modal-Key": "wrong-auth-scheme"},
                config_manager=_in_memory_config_manager(),
            )

    def test_acoustic_headers_require_endpoint(self):
        with pytest.raises(
            ValueError, match="acoustic_headers requires acoustic_endpoint"
        ):
            AudioAnalysisDeps(
                audio_profile="audio_clap_semantic",
                audio_schema="audio_content",
                acoustic_service="clap_embed",
                tenant_id="test_tenant",
                acoustic_headers={"Authorization": "Bearer modal-clap-secret"},
                config_manager=_in_memory_config_manager(),
            )

    def test_embedding_generator_receives_environment_clap_credentials(
        self, monkeypatch
    ):
        initial_token = "initial-production-key"
        monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", initial_token)
        deps = AudioAnalysisDeps(
            audio_profile="audio_clap_semantic",
            audio_schema="audio_content",
            acoustic_service="clap_embed",
            tenant_id="test_tenant",
            acoustic_endpoint="https://clap.modal.run",
            config_manager=_in_memory_config_manager(),
        )
        monkeypatch.delenv("COGNIVERSE_INFERENCE_API_KEY")

        revalidated = AudioAnalysisDeps.model_validate(deps)
        agent = AudioAnalysisAgent(deps=revalidated)

        generator = agent.embedding_generator

        assert revalidated is deps
        assert deps.acoustic_headers == {}
        assert generator._clap_endpoint_url == "https://clap.modal.run"
        assert generator._clap_headers == {"Authorization": f"Bearer {initial_token}"}
        with pytest.raises(TypeError):
            generator._clap_headers["Authorization"] = "Bearer replacement"
        assert initial_token not in repr(agent.deps)

    @pytest.mark.parametrize(
        "headers",
        [{"Authorization": "Bearer caller-specific-key"}, {}],
    )
    def test_modal_clap_endpoint_rejects_dependency_headers(self, monkeypatch, headers):
        monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", "shared-production-key")

        with pytest.raises(ValueError, match="acoustic_headers.*Modal"):
            AudioAnalysisDeps(
                audio_profile="audio_clap_semantic",
                audio_schema="audio_content",
                acoustic_service="clap_embed",
                tenant_id="test_tenant",
                acoustic_endpoint="https://clap.modal.run",
                acoustic_headers=headers,
                config_manager=_in_memory_config_manager(),
            )

    def test_modal_clap_endpoint_requires_environment_credential(self, monkeypatch):
        monkeypatch.delenv("COGNIVERSE_INFERENCE_API_KEY", raising=False)

        with pytest.raises(
            RuntimeError,
            match="Modal inference endpoint requires COGNIVERSE_INFERENCE_API_KEY",
        ):
            AudioAnalysisDeps(
                audio_profile="audio_clap_semantic",
                audio_schema="audio_content",
                acoustic_service="clap_embed",
                tenant_id="test_tenant",
                acoustic_endpoint="https://clap.modal.run",
                config_manager=_in_memory_config_manager(),
            )

    @patch("cogniverse_agents.audio_analysis_agent.AudioTranscriber")
    def test_audio_transcriber_lazy_loading(self, mock_transcriber_class):
        """Test AudioTranscriber is lazy loaded on first access"""
        mock_transcriber = MagicMock()
        mock_transcriber_class.return_value = mock_transcriber

        # Access audio_transcriber property
        transcriber = self.agent.audio_transcriber

        # Verify transcriber was loaded
        assert transcriber == mock_transcriber
        mock_transcriber_class.assert_called_once_with(model_size="base")

    def test_concurrent_first_transcriber_access_builds_one_instance(self, monkeypatch):
        callers = threading.Barrier(12)
        constructions = 0
        constructed = object()
        construction_changed = threading.Condition()
        release_construction = threading.Event()

        def build(*, model_size):
            nonlocal constructions
            assert model_size == "base"
            with construction_changed:
                constructions += 1
                construction_changed.notify_all()
            assert release_construction.wait(timeout=3)
            return constructed

        monkeypatch.setattr(
            "cogniverse_agents.audio_analysis_agent.AudioTranscriber",
            build,
        )

        def load(_):
            callers.wait(timeout=3)
            return self.agent.audio_transcriber

        with ThreadPoolExecutor(max_workers=12) as executor:
            futures = [executor.submit(load, index) for index in range(12)]
            with construction_changed:
                construction_changed.wait_for(
                    lambda: constructions == 12,
                    timeout=0.5,
                )
            release_construction.set()
            loaded = [future.result(timeout=3) for future in futures]

        assert not callers.broken
        assert constructions == 1
        assert loaded == [constructed] * 12

    def test_concurrent_first_embedding_generator_access_builds_one_instance(
        self, monkeypatch
    ):
        callers = threading.Barrier(12)
        constructions = 0
        constructed = object()
        construction_changed = threading.Condition()
        release_construction = threading.Event()

        def build():
            nonlocal constructions
            with construction_changed:
                constructions += 1
                construction_changed.notify_all()
            assert release_construction.wait(timeout=3)
            return constructed

        monkeypatch.setattr(
            "cogniverse_agents.audio_analysis_agent.AudioEmbeddingGenerator",
            build,
        )

        def load(_):
            callers.wait(timeout=3)
            return self.agent.embedding_generator

        with ThreadPoolExecutor(max_workers=12) as executor:
            futures = [executor.submit(load, index) for index in range(12)]
            with construction_changed:
                construction_changed.wait_for(
                    lambda: constructions == 12,
                    timeout=0.5,
                )
            release_construction.set()
            loaded = [future.result(timeout=3) for future in futures]

        assert not callers.broken
        assert constructions == 1
        assert loaded == [constructed] * 12

    @pytest.mark.asyncio
    async def test_search_audio_transcript_mode_uses_backend(self):
        backend = MagicMock()
        backend.search = MagicMock(return_value=[])
        self.agent._get_backend = MagicMock(return_value=backend)
        self.agent._embedding_generator = MagicMock(
            generate_acoustic_text_embedding=MagicMock(
                side_effect=AssertionError("acoustic embedding should not be used")
            )
        )

        results = await self.agent.search_audio(
            query="AI podcast", search_mode="transcript", limit=20
        )

        assert results == []
        backend.search.assert_called_once_with(
            {
                "query": "AI podcast",
                "type": "audio",
                "profile": "audio_clap_semantic",
                "strategy": "transcript_search",
                "tenant_id": "test_tenant",
                "top_k": 20,
            }
        )
        self.agent._embedding_generator.generate_acoustic_text_embedding.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "ranking", ["phased_semantic", "hybrid_semantic_bm25", "transcript_search"]
    )
    async def test_search_audio_naming_no_mode_ranks_with_a_configured_speech_default(
        self, ranking
    ):
        from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader

        backend = MagicMock()
        backend.search = MagicMock(return_value=[])
        self.agent._get_backend = MagicMock(return_value=backend)
        self.agent.schema_loader = FilesystemSchemaLoader(Path("configs/schemas"))
        self.agent._backend_config = {
            "backend": {
                "profiles": {
                    "audio_clap_semantic": {"type": "audio", "default_ranking": ranking}
                }
            }
        }
        self.agent._embedding_generator = MagicMock(
            generate_acoustic_text_embedding=MagicMock(
                side_effect=AssertionError("acoustic embedding should not be used")
            )
        )

        results = await self.agent.search_audio(query="machine learning", limit=10)

        assert results == []
        backend.search.assert_called_once_with(
            {
                "query": "machine learning",
                "type": "audio",
                "profile": "audio_clap_semantic",
                "strategy": ranking,
                "tenant_id": "test_tenant",
                "top_k": 10,
            }
        )
        self.agent._embedding_generator.generate_acoustic_text_embedding.assert_not_called()

    @pytest.mark.asyncio
    async def test_search_audio_naming_no_mode_ranks_the_shipped_profile_acoustically(
        self,
    ):
        from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
        from tests.fixtures.shipped_config import load_shipped_config

        self.agent.schema_loader = FilesystemSchemaLoader(Path("configs/schemas"))
        self.agent._backend_config = {
            "backend": load_shipped_config(Path("configs/config.json"))["backend"]
        }
        self.agent._embedding_generator = MagicMock()
        self.agent._embedding_generator.generate_acoustic_text_embedding.return_value = np.ones(
            512, dtype=np.float32
        )
        self.agent._search_by_acoustic_embedding = AsyncMock(return_value=[])
        self.agent._get_backend = MagicMock(
            side_effect=AssertionError("backend should not be used")
        )

        results = await self.agent.search_audio(query="glass breaking", limit=4)

        assert results == []
        self.agent._embedding_generator.generate_acoustic_text_embedding.assert_called_once_with(
            "glass breaking"
        )
        call_args = self.agent._search_by_acoustic_embedding.await_args.args
        assert call_args[0].shape == (512,)
        assert call_args[1] == 4
        self.agent._get_backend.assert_not_called()

    @pytest.mark.asyncio
    async def test_search_audio_semantic_mode_maps_backend_hits_exactly(self):
        backend_hit = _audio_search_hit(
            speaker_labels=["host", "guest"],
            detected_events=["intro"],
        )
        backend = MagicMock()
        backend.search = MagicMock(return_value=[backend_hit])
        self.agent._get_backend = MagicMock(return_value=backend)
        self.agent._embedding_generator = MagicMock(
            generate_acoustic_text_embedding=MagicMock(
                side_effect=AssertionError("acoustic embedding should not be used")
            )
        )

        results = await self.agent.search_audio(
            query="what was said about AI", search_mode="semantic", limit=7
        )

        backend.search.assert_called_once_with(
            {
                "query": "what was said about AI",
                "type": "audio",
                "profile": "audio_clap_semantic",
                "strategy": "phased_semantic",
                "tenant_id": "test_tenant",
                "top_k": 7,
            }
        )
        expected = AudioResult(
            audio_id="audio_001",
            audio_url="http://example.com/audio1.mp3",
            title="Test Podcast",
            transcript="This is a test podcast about AI",
            duration=300.0,
            relevance_score=0.91,
            speaker_labels=["host", "guest"],
            detected_events=["intro"],
            language="en",
            metadata=backend_hit.document.metadata,
        ).model_dump()
        assert [result.model_dump() for result in results] == [expected]
        self.agent._embedding_generator.generate_acoustic_text_embedding.assert_not_called()

    @pytest.mark.asyncio
    async def test_search_audio_acoustic_mode_still_uses_clap(self):
        query_embedding = np.ones(512, dtype=np.float32)
        self.agent._embedding_generator = MagicMock()
        self.agent._embedding_generator.generate_acoustic_text_embedding.return_value = query_embedding
        self.agent._search_by_acoustic_embedding = AsyncMock(return_value=[])
        self.agent._get_backend = MagicMock(
            side_effect=AssertionError("backend should not be used")
        )

        results = await self.agent.search_audio(
            query="sounds like thunder", search_mode="acoustic", limit=3
        )

        assert results == []
        self.agent._embedding_generator.generate_acoustic_text_embedding.assert_called_once_with(
            "sounds like thunder"
        )
        self.agent._search_by_acoustic_embedding.assert_awaited_once()
        call_args = self.agent._search_by_acoustic_embedding.await_args.args
        assert call_args[0].shape == (512,)
        assert call_args[1] == 3
        self.agent._get_backend.assert_not_called()
        assert self._schema_backend.schema_exists.call_args_list == [
            call("audio_content", tenant_id="test_tenant")
        ]

    @pytest.mark.asyncio
    async def test_search_audio_acoustic_mode_returns_empty_when_schema_missing(self):
        self._schema_backend.schema_exists.return_value = False
        self.agent._embedding_generator = MagicMock(
            generate_acoustic_text_embedding=MagicMock(
                side_effect=AssertionError("acoustic embedding should not be used")
            )
        )
        self.agent._search_by_acoustic_embedding = AsyncMock(
            side_effect=AssertionError("acoustic search must not run")
        )

        results = await self.agent.search_audio(
            query="sounds like thunder", search_mode="acoustic", limit=3
        )

        assert results == []
        assert self._schema_backend.schema_exists.call_args_list == [
            call("audio_content", tenant_id="test_tenant")
        ]
        assert self._resolve_metadata_backend.call_args_list == [
            call(self._config_manager, self._schema_loader)
        ]
        self.agent._embedding_generator.generate_acoustic_text_embedding.assert_not_called()
        self.agent._search_by_acoustic_embedding.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_search_audio_acoustic_mode_raises_when_schema_lookup_fails(self):
        self._schema_backend.schema_exists.side_effect = RuntimeError(
            "schema registry unavailable"
        )
        self.agent._embedding_generator = MagicMock(
            generate_acoustic_text_embedding=MagicMock(
                side_effect=AssertionError("acoustic embedding should not be used")
            )
        )

        with pytest.raises(RuntimeError, match="schema registry unavailable"):
            await self.agent.search_audio(
                query="sounds like thunder", search_mode="acoustic", limit=3
            )

        assert self._schema_backend.schema_exists.call_args_list == [
            call("audio_content", tenant_id="test_tenant")
        ]
        self.agent._embedding_generator.generate_acoustic_text_embedding.assert_not_called()

    @pytest.mark.asyncio
    async def test_search_audio_rejects_unknown_mode(self):
        backend = MagicMock()
        backend.search = MagicMock(
            side_effect=AssertionError("no backend search for an unknown mode")
        )
        self.agent._get_backend = MagicMock(return_value=backend)

        with pytest.raises(
            ValueError,
            match=(
                "Unknown audio search mode 'lexical'; expected one of "
                "acoustic, transcript, semantic, hybrid"
            ),
        ):
            await self.agent.search_audio(
                query="machine learning", search_mode="lexical", limit=10
            )

        backend.search.assert_not_called()

    @pytest.mark.asyncio
    async def test_search_audio_backend_failure_raises(self):
        backend = MagicMock()
        backend.search.side_effect = RuntimeError("backend unavailable")
        self.agent._get_backend = MagicMock(return_value=backend)
        self.agent._embedding_generator = MagicMock(
            generate_acoustic_text_embedding=MagicMock(
                side_effect=AssertionError("acoustic embedding should not be used")
            )
        )

        with pytest.raises(RuntimeError, match="backend unavailable"):
            await self.agent.search_audio(
                query="machine learning", search_mode="semantic", limit=10
            )

        backend.search.assert_called_once_with(
            {
                "query": "machine learning",
                "type": "audio",
                "profile": "audio_clap_semantic",
                "strategy": "phased_semantic",
                "tenant_id": "test_tenant",
                "top_k": 10,
            }
        )
        self.agent._embedding_generator.generate_acoustic_text_embedding.assert_not_called()

    @pytest.mark.asyncio
    @patch.object(AudioAnalysisAgent, "audio_transcriber", new_callable=PropertyMock)
    async def test_transcribe_audio(self, mock_transcriber, tmp_path):
        """Test audio transcription using Whisper"""
        # Mock AudioTranscriber
        mock_transcriber_obj = MagicMock()
        mock_transcriber.return_value = mock_transcriber_obj

        # Mock transcription result
        mock_transcriber_obj.transcribe_audio.return_value = {
            "full_text": "This is a test transcription",
            "segments": [
                {"start": 0.0, "end": 5.0, "text": "This is a test"},
                {"start": 5.0, "end": 10.0, "text": "transcription"},
            ],
            "language": "en",
            "duration": 10.0,
        }

        # Stub the locator: agent.transcribe_audio resolves audio_url via
        # MediaLocator before handing off to the transcriber. Returning a
        # known on-disk path keeps the unit test boundary at the agent's
        # own logic without performing real HTTP fetches.
        clip = tmp_path / "audio.mp3"
        clip.write_bytes(b"")
        self.agent._locator = MagicMock()
        self.agent._locator.localize.return_value = clip
        self.agent._locator.to_canonical_uri.return_value = f"file://{clip}"

        result = await self.agent.transcribe_audio("http://example.com/audio.mp3")

        # Verify result
        assert isinstance(result, TranscriptionResult)
        assert result.text == "This is a test transcription"
        assert len(result.segments) == 2
        assert result.language == "en"
        assert result.confidence == 1.0

    @pytest.mark.asyncio
    async def test_transcribe_audio_via_vllm_sidecar(
        self, tmp_path, monkeypatch, voice_detector
    ):
        """Sidecar path POSTs multipart to vLLM /v1/audio/transcriptions.

        Pins the agent against the vLLM Whisper contract — the chart-deployed
        endpoint. The legacy deploy/whisper path served /v1/transcribe with
        a JSON ``audio_b64`` body and was removed when ASR migrated to
        vLLM; this test would have caught that the agent was still using
        the dead endpoint.
        """
        clip = tmp_path / "audio.wav"
        clip_bytes = _write_tone(clip, seconds=1.5)

        response = {
            "text": "hello world",
            "language": "en",
            "duration": 1.23,
            "segments": [
                {"start": 0.0, "end": 1.0, "text": "hello"},
                {"start": 1.0, "end": 1.23, "text": "world"},
            ],
        }

        token = "modal-whisper-secret"
        monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", token)
        agent = AudioAnalysisAgent(
            deps=AudioAnalysisDeps(
                audio_profile="audio_clap_semantic",
                audio_schema="audio_content",
                acoustic_service="clap_embed",
                tenant_id="test_tenant",
                whisper_endpoint="https://whisper.modal.run",
                voice_endpoint=voice_detector.url,
                config_manager=_in_memory_config_manager(),
            )
        )
        monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", "rotated-after-startup")
        monkeypatch.setattr(agent, "_get_audio_path", lambda _: str(clip))

        with _transcription_server(response) as (base_url, captured_requests):
            agent._whisper_endpoint = base_url
            result = await agent.transcribe_audio(f"file://{clip}")

        # The detector is asked once about the clip, without the
        # transcription endpoint's credential.
        assert voice_detector.requests == [
            (pcm16_wav_samples(clip_bytes).tobytes(), None)
        ]
        assert len(captured_requests) == 2
        for request, response_format in zip(
            captured_requests, (b"verbose_json", b"json")
        ):
            assert request["path"] == "/v1/audio/transcriptions"
            assert request["authorization"] == f"Bearer {token}"
            assert str(request["content_type"]).startswith(
                "multipart/form-data; boundary="
            )
            request_body = request["body"]
            assert isinstance(request_body, bytes)
            assert b'filename="audio.wav"' in request_body
            assert clip_bytes in request_body
            assert b'name="model"\r\n\r\nopenai/whisper-large-v3-turbo' in request_body
            assert (
                b'name="response_format"\r\n\r\n' + response_format + b"\r\n"
                in request_body
            )
            assert b'name="temperature"\r\n\r\n0.0\r\n' in request_body
            assert b'name="seed"\r\n\r\n0\r\n' in request_body
        with pytest.raises(TypeError):
            agent._whisper_headers["Authorization"] = "Bearer replacement"
        assert token not in repr(agent.deps)

        assert result.text == "hello world"
        assert result.language == "en"
        assert len(result.segments) == 2
        assert result.segments[0]["start"] == 0.0
        assert result.segments[0]["text"] == "hello"

    @pytest.mark.asyncio
    async def test_an_improbable_timed_answer_is_transcribed_as_no_speech(
        self, tmp_path, monkeypatch
    ):
        """Music the server answers with a phrase it gives little probability,
        timed and untimed alike: the chunk transcribes empty and is asked
        nothing more."""
        clip = tmp_path / "audio.wav"
        _write_tone(clip, seconds=1.5)
        response = {
            "text": " I'm going to go.",
            "language": "en",
            "duration": 1.5,
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.5,
                    "text": " I'm going to go.",
                    "avg_logprob": -1.2125845374539495,
                }
            ],
        }
        agent = _agent_for_remote_transcription("http://unused", "Bearer t")
        monkeypatch.setattr(agent, "_get_audio_path", lambda _: str(clip))

        with _transcription_server(response) as (base_url, captured_requests):
            agent._whisper_endpoint = base_url
            result = await agent.transcribe_audio(f"file://{clip}")

        assert [
            re.search(
                rb'name="response_format"\r\n\r\n([a-z_]+)\r\n', request["body"]
            ).group(1)
            for request in captured_requests
        ] == [b"verbose_json", b"json"]
        assert (result.text, result.segments, result.language) == ("", [], "en")

    @pytest.mark.asyncio
    async def test_a_clip_with_no_voice_is_transcribed_empty_without_a_request(
        self, tmp_path, monkeypatch, voice_detector
    ):
        clip = tmp_path / "audio.wav"
        clip_bytes = _write_tone(clip, seconds=1.5)
        voice_detector.heard = lambda samples: "none"
        response = {
            "text": " Thank you.",
            "language": "en",
            "duration": 1.5,
            "segments": [{"start": 0.0, "end": 1.5, "text": " Thank you."}],
        }

        with _transcription_server(response) as (base_url, captured_requests):
            agent = _agent_for_remote_transcription(base_url, "Bearer t")
            monkeypatch.setattr(agent, "_get_audio_path", lambda _: str(clip))
            result = await agent.transcribe_audio(f"file://{clip}")

        assert captured_requests == []
        assert voice_detector.requests == [
            (pcm16_wav_samples(clip_bytes).tobytes(), None)
        ]
        assert (result.text, result.segments, result.language) == ("", [], "unknown")

    @pytest.mark.asyncio
    async def test_a_voice_detector_giving_no_answer_stops_the_transcription(
        self, tmp_path, monkeypatch, voice_detector
    ):
        clip = tmp_path / "audio.wav"
        _write_tone(clip, seconds=1.5)
        voice_detector.fail_status = 503
        response = {
            "text": " hello",
            "language": "en",
            "duration": 1.5,
            "segments": [{"start": 0.0, "end": 1.5, "text": " hello"}],
        }

        with _transcription_server(response) as (base_url, captured_requests):
            agent = _agent_for_remote_transcription(base_url, "Bearer t")
            monkeypatch.setattr(agent, "_get_audio_path", lambda _: str(clip))
            with pytest.raises(VoiceDetectionError) as caught:
                await agent.transcribe_audio(f"file://{clip}")

        assert caught.value.args == (
            f"voice detection at {voice_detector.url}/detect/voice gave no answer "
            'for chunk 0 (0.00-1.50s): HTTP 503: {"detail":"detector failing"}',
        )
        assert captured_requests == []

    @pytest.mark.asyncio
    async def test_a_voice_detector_that_is_down_stops_the_transcription(
        self, tmp_path, monkeypatch
    ):
        clip = tmp_path / "audio.wav"
        _write_tone(clip, seconds=1.5)
        down = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
        host, port = down.server_address
        down.server_close()
        response = {
            "text": " hello",
            "language": "en",
            "duration": 1.5,
            "segments": [{"start": 0.0, "end": 1.5, "text": " hello"}],
        }

        with _transcription_server(response) as (base_url, captured_requests):
            agent = AudioAnalysisAgent(
                deps=AudioAnalysisDeps(
                    audio_profile="audio_clap_semantic",
                    audio_schema="audio_content",
                    acoustic_service="clap_embed",
                    tenant_id="test_tenant",
                    whisper_endpoint=base_url,
                    voice_endpoint=f"http://{host}:{port}",
                    config_manager=_in_memory_config_manager(),
                )
            )
            monkeypatch.setattr(agent, "_get_audio_path", lambda _: str(clip))
            with pytest.raises(VoiceDetectionError) as caught:
                await agent.transcribe_audio(f"file://{clip}")

        assert (caught.value.url, caught.value.chunk_index) == (
            f"http://{host}:{port}/detect/voice",
            0,
        )
        assert type(caught.value.__cause__) is requests.ConnectionError
        assert captured_requests == []

    @pytest.mark.asyncio
    async def test_transcription_outage_propagates_without_leaking_key(
        self, tmp_path, monkeypatch
    ):
        clip = tmp_path / "audio.wav"
        _write_tone(clip)
        token = "remote-whisper-secret"
        unavailable = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
        host, port = unavailable.server_address
        unavailable.server_close()
        agent = _agent_for_remote_transcription(
            f"http://{host}:{port}", f"Bearer {token}"
        )
        monkeypatch.setattr(agent, "_get_audio_path", lambda _: str(clip))

        with pytest.raises(requests.ConnectionError) as caught:
            await agent.transcribe_audio(f"file://{clip}")

        assert token not in str(caught.value)

    @pytest.mark.asyncio
    async def test_concurrent_modal_transcriptions_are_isolated_and_non_blocking(
        self, monkeypatch, tmp_path
    ):
        request_count = 8
        token = "remote-whisper-secret"
        clips = []
        clip_bytes = []
        for index in range(request_count):
            clip = tmp_path / f"clip-{index}.wav"
            clip_bytes.append(_write_tone(clip, frequency=300.0 + 40.0 * index))
            clips.append(clip)

        all_requests_started = threading.Barrier(request_count)
        release = threading.Event()

        def response_for(request_body: bytes):
            names = re.findall(rb'filename="clip-(\d+)\.wav"', request_body)
            assert len(names) == 1, request_body[:200]
            index = int(names[0])
            assert 0 <= index < request_count
            return {
                "text": f"transcript-{index}",
                "language": "en",
                "duration": 1.0,
                "segments": [
                    {
                        "start": 0.0,
                        "end": (index + 1) / 10,
                        "text": f"transcript-{index}",
                    }
                ],
            }

        async def prove_event_loop_progress():
            await asyncio.sleep(0.05)
            release.set()
            return "event-loop-progressed"

        with _transcription_server(
            response_for,
            arrival_barrier=all_requests_started,
            release_response=release,
        ) as (base_url, captured_requests):
            agent = _agent_for_remote_transcription(base_url, f"Bearer {token}")
            monkeypatch.setattr(agent, "_get_audio_path", lambda audio_url: audio_url)
            gathered = await asyncio.wait_for(
                asyncio.gather(
                    *(agent.transcribe_audio(str(clip)) for clip in clips),
                    prove_event_loop_progress(),
                ),
                timeout=6,
            )

        results = gathered[:-1]
        assert gathered[-1] == "event-loop-progressed"
        assert [result.text for result in results] == [
            f"transcript-{index}" for index in range(request_count)
        ]
        assert [result.language for result in results] == ["en"] * request_count
        assert [result.confidence for result in results] == [1.0] * request_count
        assert [result.segments for result in results] == [
            [
                {
                    "start": 0.0,
                    "end": (index + 1) / 10,
                    "text": f"transcript-{index}",
                }
            ]
            for index in range(request_count)
        ]
        assert len(captured_requests) == 2 * request_count
        assert sorted(
            (
                re.search(rb'filename="clip-(\d+)\.wav"', request["body"]).group(1),
                re.search(
                    rb'name="response_format"\r\n\r\n([a-z_]+)\r\n', request["body"]
                ).group(1),
            )
            for request in captured_requests
        ) == sorted(
            (str(index).encode(), response_format)
            for index in range(request_count)
            for response_format in (b"verbose_json", b"json")
        )
        assert {request["path"] for request in captured_requests} == {
            "/v1/audio/transcriptions"
        }
        assert {request["authorization"] for request in captured_requests} == {
            f"Bearer {token}"
        }
        captured_bodies = [request["body"] for request in captured_requests]
        for index in range(request_count):
            assert any(
                f'filename="clip-{index}.wav"'.encode() in body
                and clip_bytes[index] in body
                for body in captured_bodies
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("response", "message"),
        [
            ([], "$: expected an object"),
            (
                {"language": "en", "duration": 1.0, "segments": []},
                "$.text: field is required",
            ),
            (
                {
                    "text": 7,
                    "language": "en",
                    "duration": 1.0,
                    "segments": [],
                },
                "$.text: expected a string",
            ),
            (
                {"text": "ok", "duration": 1.0, "segments": []},
                "$.language: field is required",
            ),
            (
                {
                    "text": "ok",
                    "language": 7,
                    "duration": 1.0,
                    "segments": [],
                },
                "$.language: expected a non-empty string",
            ),
            (
                {
                    "text": "ok",
                    "language": "   ",
                    "duration": 1.0,
                    "segments": [],
                },
                "$.language: expected a non-empty string",
            ),
            (
                {"text": "ok", "language": "en", "segments": []},
                "$.duration: field is required",
            ),
            (
                {
                    "text": "ok",
                    "language": "en",
                    "duration": "1.0",
                    "segments": [],
                },
                "$.duration: expected a finite non-negative number",
            ),
            (
                {"text": "ok", "language": "en", "duration": False, "segments": []},
                "$.duration: expected a finite non-negative number",
            ),
            (
                {
                    "text": "ok",
                    "language": "en",
                    "duration": -0.1,
                    "segments": [],
                },
                "$.duration: expected a finite non-negative number",
            ),
            (
                {"text": "ok", "language": "en", "duration": 1.0},
                "$.segments: field is required",
            ),
            (
                {
                    "text": "ok",
                    "language": "en",
                    "duration": 1.0,
                    "segments": {},
                },
                "$.segments: expected a list",
            ),
            (
                {
                    "text": "ok",
                    "language": "en",
                    "duration": 1.0,
                    "segments": [7],
                },
                "$.segments[0]: expected an object",
            ),
            (
                {
                    "text": "ok",
                    "language": "en",
                    "duration": 1.0,
                    "segments": [{"end": 1.0, "text": "ok"}],
                },
                "$.segments[0].start: field is required",
            ),
            (
                {
                    "text": "ok",
                    "language": "en",
                    "duration": 1.0,
                    "segments": [{"start": "0.0", "end": 1.0, "text": "ok"}],
                },
                "$.segments[0].start: expected a finite non-negative number",
            ),
            (
                {
                    "text": "ok",
                    "language": "en",
                    "duration": 1.0,
                    "segments": [{"start": -0.1, "end": 1.0, "text": "ok"}],
                },
                "$.segments[0].start: expected a finite non-negative number",
            ),
            (
                {
                    "text": "ok",
                    "language": "en",
                    "duration": 1.0,
                    "segments": [{"start": 0.0, "text": "ok"}],
                },
                "$.segments[0].end: field is required",
            ),
            (
                {
                    "text": "ok",
                    "language": "en",
                    "duration": 1.0,
                    "segments": [{"start": 0.0, "end": False, "text": "ok"}],
                },
                "$.segments[0].end: expected a finite non-negative number",
            ),
            (
                {
                    "text": "ok",
                    "language": "en",
                    "duration": 1.0,
                    "segments": [{"start": 0.75, "end": 0.5, "text": "ok"}],
                },
                "$.segments[0].end: must be greater than or equal to start",
            ),
            (
                {
                    "text": "ok",
                    "language": "en",
                    "duration": 1.0,
                    "segments": [{"start": 0.0, "end": 1.0}],
                },
                "$.segments[0].text: field is required",
            ),
            (
                {
                    "text": "ok",
                    "language": "en",
                    "duration": 1.0,
                    "segments": [{"start": 0.0, "end": 1.0, "text": 7}],
                },
                "$.segments[0].text: expected a string",
            ),
        ],
    )
    async def test_remote_transcription_rejects_malformed_success_response(
        self, response, message, tmp_path, monkeypatch
    ):
        clip = tmp_path / "audio.wav"
        _write_tone(clip)

        with _transcription_server(response) as (base_url, captured_requests):
            agent = _agent_for_remote_transcription(
                base_url, "Bearer remote-whisper-secret"
            )
            monkeypatch.setattr(agent, "_get_audio_path", lambda _: str(clip))

            with pytest.raises(ValueError, match=re.escape(message)) as caught:
                await agent.transcribe_audio(f"file://{clip}")

        assert len(captured_requests) == 1
        assert f"{base_url}/v1/audio/transcriptions" in str(caught.value)

    @pytest.mark.asyncio
    async def test_a_segment_timed_past_the_chunk_is_clamped_to_it(
        self, tmp_path, monkeypatch, caplog
    ):
        # Recorded from the live server (v_-vnSFKJNB94 chunk 3): "Thank you."
        # timed to 29.98 s on an 18.77 s chunk.
        recorded = {
            "duration": 18.769625,
            "language": "en",
            "text": " Thank you.",
            "segments": [
                {
                    "id": 0,
                    "avg_logprob": -1.0546308162622153,
                    "compression_ratio": 0.5789473684210527,
                    "end": 29.98,
                    "no_speech_prob": None,
                    "seek": 0,
                    "start": 0.0,
                    "temperature": 0.0,
                    "text": " Thank you.",
                    "tokens": [1044, 291, 13],
                }
            ],
            "words": None,
        }
        clip = tmp_path / "audio.wav"
        _write_tone(clip, seconds=float(recorded["duration"]))

        def answer(body: bytes) -> dict:
            if b'name="response_format"\r\n\r\njson\r\n' in body:
                return {"text": recorded["text"]}
            return recorded

        with _transcription_server(answer) as (base_url, _):
            agent = _agent_for_remote_transcription(
                base_url, "Bearer remote-whisper-secret"
            )
            monkeypatch.setattr(agent, "_get_audio_path", lambda _: str(clip))
            with caplog.at_level(
                logging.DEBUG,
                logger="cogniverse_core.common.models.whisper_transcription",
            ):
                result = await agent.transcribe_audio(f"file://{clip}")

        # The chunk is music: "Thank you." scores a mean log-probability of
        # -1.05, so the chunk keeps no text.
        assert (result.text, result.segments) == ("", [])
        assert [
            record.getMessage()
            for record in caplog.records
            if record.name == "cogniverse_core.common.models.whisper_transcription"
        ] == ["segment time 29.98s is past the chunk's 18.77s; clamped"]
        assert _parse_remote_transcription(recorded, "http://asr")["segments"] == [
            {"start": 0.0, "end": 18.769625, "text": "Thank you."}
        ]

    @pytest.mark.asyncio
    async def test_remote_transcription_rejects_non_json_success_response(
        self, tmp_path, monkeypatch
    ):
        clip = tmp_path / "audio.wav"
        _write_tone(clip)

        with _transcription_server({}, raw_body=b"not-json") as (base_url, _):
            agent = _agent_for_remote_transcription(
                base_url, "Bearer remote-whisper-secret"
            )
            monkeypatch.setattr(agent, "_get_audio_path", lambda _: str(clip))

            with pytest.raises(
                ValueError, match="response body is not valid JSON"
            ) as caught:
                await agent.transcribe_audio(f"file://{clip}")

        assert f"{base_url}/v1/audio/transcriptions" in str(caught.value)

    @pytest.mark.asyncio
    async def test_a_timed_answer_without_segments_leaves_the_text_spanning_the_chunk(
        self, tmp_path, monkeypatch
    ):
        clip = tmp_path / "audio.wav"
        _write_tone(clip)

        response = {
            "text": "ok",
            "language": "en",
            "duration": 0.5,
            "segments": [],
        }

        with _transcription_server(response) as (base_url, captured_requests):
            agent = _agent_for_remote_transcription(
                base_url, "Bearer remote-whisper-secret"
            )
            monkeypatch.setattr(agent, "_get_audio_path", lambda _: str(clip))
            result = await agent.transcribe_audio(f"file://{clip}")

        assert result.text == "ok"
        assert result.segments == [{"start": 0.0, "end": 1.0, "text": "ok"}]
        assert [
            re.search(
                rb'name="response_format"\r\n\r\n([a-z_]+)\r\n', request["body"]
            ).group(1)
            for request in captured_requests
        ] == [b"verbose_json", b"json"] + [b"verbose_json"] * 5

    @pytest.mark.asyncio
    async def test_an_empty_answer_for_sound_is_asked_again_for_the_same_chunk(
        self, tmp_path, monkeypatch
    ):
        clip = tmp_path / "audio.wav"
        clip_bytes = _write_tone(clip)
        answers = [
            {"text": "", "language": "en", "duration": 1.0, "segments": []},
            {"text": " hello"},
            {
                "text": " hello",
                "language": "en",
                "duration": 1.0,
                "segments": [{"start": 0.0, "end": 1.0, "text": " hello"}],
            },
        ]

        with _transcription_server(lambda body: answers.pop(0)) as (
            base_url,
            captured_requests,
        ):
            agent = _agent_for_remote_transcription(
                base_url, "Bearer remote-whisper-secret"
            )
            monkeypatch.setattr(agent, "_get_audio_path", lambda _: str(clip))
            result = await agent.transcribe_audio(f"file://{clip}", language="en")

        assert (result.text, result.language, result.segments) == (
            "hello",
            "en",
            [{"start": 0.0, "end": 1.0, "text": "hello"}],
        )
        assert [
            re.search(
                rb'name="response_format"\r\n\r\n([a-z_]+)\r\n', request["body"]
            ).group(1)
            for request in captured_requests
        ] == [b"verbose_json", b"json", b"verbose_json"]
        assert [
            re.search(
                rb'name="temperature"\r\n\r\n([0-9.]+)\r\n', request["body"]
            ).group(1)
            for request in captured_requests
        ] == [b"0.0", b"0.0", b"0.2"]
        assert all(clip_bytes in request["body"] for request in captured_requests)

    @pytest.mark.asyncio
    async def test_an_empty_answer_for_sound_on_every_attempt_raises_naming_it(
        self, tmp_path, monkeypatch
    ):
        clip = tmp_path / "audio.wav"
        _write_tone(clip)
        empty = {"text": "", "language": "en", "duration": 1.0, "segments": []}

        with _transcription_server(empty) as (base_url, captured_requests):
            agent = _agent_for_remote_transcription(
                base_url, "Bearer remote-whisper-secret"
            )
            monkeypatch.setattr(agent, "_get_audio_path", lambda _: str(clip))
            with pytest.raises(EmptyTranscriptError) as caught:
                await agent.transcribe_audio(f"file://{clip}")

        loudest = loudest_frame_dbfs(
            (3000 * np.sin(2 * np.pi * 440.0 * np.arange(16000) / 16000)).astype(
                np.int16
            )
        )
        assert str(caught.value) == (
            f"{clip}: chunk 0 (0.00-1.00s, loudest frame {loudest:.1f} dBFS) "
            "carries sound but came back with an empty transcript on all "
            f"{TRANSCRIBE_ATTEMPTS} attempts"
        )
        assert len(captured_requests) == 2 * TRANSCRIBE_ATTEMPTS

    @pytest.mark.asyncio
    async def test_a_chunk_that_never_decodes_with_timestamps_keeps_untimed_text(
        self, tmp_path, monkeypatch
    ):
        clip = tmp_path / "audio.wav"
        _write_tone(clip)

        def answer(body: bytes) -> dict:
            if b'name="response_format"\r\n\r\njson\r\n' in body:
                return {"text": " *BANG* *BANG*"}
            return {"text": "", "language": "en", "duration": 1.0, "segments": []}

        with _transcription_server(answer) as (base_url, captured_requests):
            agent = _agent_for_remote_transcription(
                base_url, "Bearer remote-whisper-secret"
            )
            monkeypatch.setattr(agent, "_get_audio_path", lambda _: str(clip))
            result = await agent.transcribe_audio(f"file://{clip}")

        assert (result.text, result.language, result.segments) == (
            "*BANG* *BANG*",
            "en",
            [{"start": 0.0, "end": 1.0, "text": "*BANG* *BANG*"}],
        )
        assert [
            re.search(
                rb'name="response_format"\r\n\r\n([a-z_]+)\r\n', request["body"]
            ).group(1)
            for request in captured_requests
        ] == [b"verbose_json", b"json"] + [b"verbose_json"] * 5

    @pytest.mark.asyncio
    async def test_an_untimed_answer_without_text_is_refused_naming_the_field(
        self, tmp_path, monkeypatch
    ):
        clip = tmp_path / "audio.wav"
        _write_tone(clip)

        def answer(body: bytes) -> dict:
            if b'name="response_format"\r\n\r\njson\r\n' in body:
                return {"usage": {"type": "duration", "seconds": 1}}
            return {"text": "", "language": "en", "duration": 1.0, "segments": []}

        with _transcription_server(answer) as (base_url, _):
            agent = _agent_for_remote_transcription(
                base_url, "Bearer remote-whisper-secret"
            )
            monkeypatch.setattr(agent, "_get_audio_path", lambda _: str(clip))
            with pytest.raises(ValueError) as caught:
                await agent.transcribe_audio(f"file://{clip}")

        assert str(caught.value) == (
            f"Remote transcription response from {base_url}/v1/audio/transcriptions "
            "has invalid $.text: field is required"
        )

    @pytest.mark.asyncio
    async def test_a_long_clip_is_sent_one_chunk_per_request_and_offset(
        self, tmp_path, monkeypatch
    ):
        clip = tmp_path / "long.wav"
        # Silent at 29.5 s, inside the last second of the first 30 s.
        _write_tone(clip, seconds=45.0, quiet_from=472000)

        def answer(body: bytes) -> dict:
            data = body[body.index(b"RIFF") : body.rindex(b"\r\n--")]
            with wave.open(io.BytesIO(data), "rb") as reader:
                seconds = reader.getnframes() / 16000
            text = f" {seconds:.4f}s"
            return {
                "text": text,
                "language": "en",
                "duration": seconds,
                "segments": [{"start": 0.0, "end": seconds, "text": text}],
            }

        with _transcription_server(answer) as (base_url, captured_requests):
            agent = _agent_for_remote_transcription(
                base_url, "Bearer remote-whisper-secret"
            )
            monkeypatch.setattr(agent, "_get_audio_path", lambda _: str(clip))
            result = await agent.transcribe_audio(f"file://{clip}")

        assert len(captured_requests) == 2
        assert result.segments == [
            {"start": 0.0, "end": 29.5, "text": "29.5000s"},
            {"start": 29.5, "end": 45.0, "text": "15.5000s"},
        ]
        assert result.text == "29.5000s 15.5000s"

    @pytest.mark.asyncio
    @patch.object(AudioAnalysisAgent, "audio_transcriber", new_callable=PropertyMock)
    async def test_find_similar_audio_semantic(self, mock_transcriber, tmp_path):
        """Test finding similar audio using semantic similarity"""
        # Mock transcriber
        mock_transcriber_obj = MagicMock()
        mock_transcriber.return_value = mock_transcriber_obj
        mock_transcriber_obj.transcribe_audio.return_value = {
            "full_text": "Test transcription",
            "segments": [],
            "language": "en",
        }
        self.agent._search_transcript = AsyncMock(return_value=["stub"])

        clip = tmp_path / "ref.mp3"
        clip.write_bytes(b"")
        self.agent._locator = MagicMock()
        self.agent._locator.localize.return_value = clip
        self.agent._locator.to_canonical_uri.return_value = f"file://{clip}"

        results = await self.agent.find_similar_audio(
            reference_audio_url="http://example.com/ref.mp3",
            similarity_type="semantic",
            limit=20,
        )

        # Verify transcription was called
        mock_transcriber_obj.transcribe_audio.assert_called_once()
        self.agent._search_transcript.assert_awaited_once_with("Test transcription", 20)
        assert results == ["stub"]

    def test_get_audio_path_local(self, tmp_path):
        """Test getting local audio path"""
        clip = tmp_path / "audio.mp3"
        clip.write_bytes(b"")

        result = self.agent._get_audio_path(str(clip))

        # MediaLocator's file:// short-circuit returns the canonical path
        # unchanged — no copy, no cache entry.
        assert result == str(clip)

    def test_get_audio_path_url(self, tmp_path):
        """Test downloading audio from URL via MediaLocator"""
        # Stub the locator boundary: assert that bare-URL inputs are
        # canonicalized then handed to the locator's localize. The locator
        # itself is exercised end-to-end in the integration tests.
        clip = tmp_path / "audio.mp3"
        clip.write_bytes(b"fake audio data")

        self.agent._locator = MagicMock()
        self.agent._locator.localize.return_value = clip
        self.agent._locator.to_canonical_uri.return_value = (
            "http://example.com/audio.mp3"
        )

        result = self.agent._get_audio_path("http://example.com/audio.mp3")

        assert result == str(clip)
        self.agent._locator.to_canonical_uri.assert_called_once_with(
            "http://example.com/audio.mp3"
        )
        self.agent._locator.localize.assert_called_once_with(
            "http://example.com/audio.mp3"
        )

    @pytest.mark.asyncio
    async def test_dspy_to_a2a_output(self):
        """Test DSPy output to A2A format conversion"""
        # Create sample results
        results = [
            AudioResult(
                audio_id="audio_001",
                audio_url="http://example.com/audio1.mp3",
                title="Test Audio",
                transcript="This is a test",
                duration=120.0,
                relevance_score=0.85,
                speaker_labels=["Speaker A"],
                detected_events=["speech"],
                language="en",
            )
        ]

        # Convert to A2A output
        a2a_output = self.agent._dspy_to_a2a_output({"results": results, "count": 1})

        # Verify format
        assert a2a_output["status"] == "success"
        assert a2a_output["result_type"] == "audio_search_results"
        assert a2a_output["count"] == 1
        assert len(a2a_output["results"]) == 1
        assert a2a_output["results"][0]["audio_id"] == "audio_001"
        assert a2a_output["results"][0]["language"] == "en"

    def test_get_agent_skills(self):
        """Test agent skills definition"""
        skills = self.agent._get_agent_skills()

        # Verify skills — exactly the three real ones after removing the
        # dead stub skills (event detection / diarization / music classify).
        assert len(skills) == 3
        skill_names = [s["name"] for s in skills]
        assert "search_audio" in skill_names
        assert "transcribe_audio" in skill_names
        assert "find_similar_audio" in skill_names
        # Removed dead stub skills must no longer be advertised.
        assert "detect_audio_events" not in skill_names
        assert "identify_speakers" not in skill_names
        assert "classify_music" not in skill_names


class TestAudioSearchEventLoop:
    """Audio search/transcription must not block the event loop on HTTP."""

    def _bare_agent(self, **attrs):
        agent = object.__new__(AudioAnalysisAgent)
        agent._tenant_id = "acme:acme"
        agent._vespa_endpoint = "http://vespa:8080"
        agent._deployed_audio_schema = None
        agent._audio_profile = "audio_clap_semantic"
        agent._audio_schema = "audio_content"
        agent._acoustic_service = "clap_embed"
        agent._backend_type = "vespa"
        agent._backend_config = {}
        agent.bind_config_manager(_in_memory_config_manager())
        agent.schema_loader = None
        for k, v in attrs.items():
            setattr(agent, k, v)
        return agent

    @pytest.mark.asyncio
    async def test_search_transcript_offloads_blocking_backend_search(
        self, monkeypatch
    ):
        """Transcript search offloads the synchronous backend call off loop."""
        release = threading.Event()

        def blocking_search(query_dict):
            assert query_dict == {
                "query": "q",
                "type": "audio",
                "profile": "audio_clap_semantic",
                "strategy": "transcript_search",
                "tenant_id": "acme:acme",
                "top_k": 5,
            }
            assert release.wait(timeout=5), "event loop was blocked by backend.search"
            return []

        agent = self._bare_agent()
        agent._get_backend = MagicMock(
            return_value=SimpleNamespace(search=blocking_search)
        )

        async def releaser():
            await asyncio.sleep(0.05)
            release.set()

        results, _ = await asyncio.wait_for(
            asyncio.gather(agent._search_transcript("q", 5), releaser()),
            timeout=5,
        )
        assert results == []
        agent._get_backend.assert_called_once()

    @pytest.mark.asyncio
    async def test_transcribe_via_sidecar_offloaded(self, monkeypatch, tmp_path):
        """transcribe_audio offloads the synchronous _transcribe_via_sidecar
        helper (blocking file read + POST) off the event loop."""
        audio = tmp_path / "clip.wav"
        _write_tone(audio)
        release = threading.Event()

        class _Resp:
            status_code = 200

            def __init__(self, body):
                self._body = body

            def raise_for_status(self):
                return None

            def json(self):
                return self._body

        posted = []

        def blocking_post(url, **kwargs):
            posted.append(url)
            assert release.wait(timeout=5), "event loop was blocked by requests.post"
            if url == "http://voice:8080/detect/voice":
                return _Resp(
                    {
                        "heard": "speech",
                        "rule": "0123456789abcdef",
                        "voiced_s": 0.9,
                        "clear_s": 0.8,
                        "event_share": 0.9,
                    }
                )
            return _Resp(
                {
                    "text": "hello world",
                    "language": "en",
                    "segments": [],
                    "duration": 1.0,
                }
            )

        monkeypatch.setattr("requests.post", blocking_post)
        agent = self._bare_agent(
            _whisper_endpoint="http://asr:8000",
            _whisper_headers={},
            _whisper_model="whisper-1",
            _voice_endpoint="http://voice:8080",
            _voice_headers={},
        )
        monkeypatch.setattr(agent, "_get_audio_path", lambda url: str(audio))

        async def releaser():
            await asyncio.sleep(0.05)
            release.set()

        result, _ = await asyncio.wait_for(
            asyncio.gather(agent.transcribe_audio(str(audio)), releaser()),
            timeout=5,
        )
        assert result.text == "hello world"
        assert result.language == "en"
        assert posted[0] == "http://voice:8080/detect/voice"
        assert set(posted[1:]) == {"http://asr:8000/v1/audio/transcriptions"}


class _Vec:
    def tolist(self):
        return [0.0, 0.0]


class _EmptyVespaResp:
    status_code = 200

    def json(self):
        return {"root": {"children": []}}


def _bare_acoustic_agent(blocking_embed):
    agent = object.__new__(AudioAnalysisAgent)
    agent._tenant_id = "test:test"
    agent._vespa_endpoint = "http://fake-vespa:8080"
    agent._deployed_audio_schema = None
    agent._audio_profile = "audio_clap_semantic"
    agent._audio_schema = "audio_content"
    agent._acoustic_service = "clap_embed"
    agent.schema_loader = FilesystemSchemaLoader(Path("configs/schemas"))
    agent._embedding_generator = SimpleNamespace(
        generate_acoustic_text_embedding=blocking_embed
    )
    return agent


@pytest.mark.asyncio
async def test_search_hybrid_offloads_blocking_backend_search(monkeypatch):
    """Hybrid text search offloads the synchronous backend call off loop."""
    release = threading.Event()
    blocking_embed = MagicMock(
        side_effect=AssertionError("acoustic embedding should not be used")
    )

    def blocking_search(query_dict):
        assert query_dict == {
            "query": "q",
            "type": "audio",
            "profile": "audio_clap_semantic",
            "strategy": "hybrid_semantic_bm25",
            "tenant_id": "test:test",
            "top_k": 5,
        }
        assert release.wait(timeout=5), "event loop was blocked by backend.search"
        return []

    agent = _bare_acoustic_agent(blocking_embed)
    agent._get_backend = MagicMock(return_value=SimpleNamespace(search=blocking_search))

    async def releaser():
        await asyncio.sleep(0.05)
        release.set()

    results, _ = await asyncio.wait_for(
        asyncio.gather(agent._search_hybrid("q", 5), releaser()), timeout=5
    )
    assert results == []
    agent._get_backend.assert_called_once()
    agent._embedding_generator.generate_acoustic_text_embedding.assert_not_called()


@pytest.mark.asyncio
async def test_search_acoustic_offloads_blocking_clap_encode(monkeypatch):
    """Same contract for the pure-acoustic search mode."""
    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader

    release = threading.Event()

    def blocking_embed(query):
        assert release.wait(timeout=5), "event loop was blocked by CLAP encode"
        return _Vec()

    agent = _bare_acoustic_agent(blocking_embed)
    schema_backend = MagicMock()
    schema_backend.schema_exists = MagicMock(return_value=True)
    config_manager = _in_memory_config_manager()
    schema_loader = FilesystemSchemaLoader(Path("configs/schemas"))
    agent._config_manager = config_manager
    agent.schema_loader = schema_loader
    resolve = MagicMock(return_value=schema_backend)
    monkeypatch.setattr(BackendRegistry, "get_metadata_backend", resolve)
    monkeypatch.setattr(
        "cogniverse_agents.search.vespa_query.vespa_search_post",
        lambda endpoint, params, *, timeout_s, correlation_id: _EmptyVespaResp(),
    )

    async def releaser():
        await asyncio.sleep(0.05)
        release.set()

    results, _ = await asyncio.wait_for(
        asyncio.gather(agent._search_acoustic("q", 5), releaser()), timeout=5
    )
    assert results == []
    assert schema_backend.schema_exists.call_args_list == [
        call("audio_content", tenant_id="test:test"),
        call("audio_content", tenant_id="test:test"),
    ]
    assert resolve.call_args_list == [
        call(config_manager, schema_loader),
        call(config_manager, schema_loader),
    ]


@pytest.mark.asyncio
async def test_local_whisper_transcription_offloads_blocking_model():
    """The in-process Whisper fallback is a heavy blocking model forward —
    same offload contract as the sidecar branch above it."""
    release = threading.Event()

    class _BlockingTranscriber:
        def transcribe_audio(self, video_path, output_dir=None):
            assert release.wait(timeout=5), "event loop was blocked by whisper"
            return {
                "full_text": "hi",
                "segments": [],
                "language": "en",
                "duration": 1.0,
            }

    agent = object.__new__(AudioAnalysisAgent)
    agent._whisper_endpoint = None
    agent._deployed_audio_schema = None
    agent._audio_transcriber = _BlockingTranscriber()
    agent._get_audio_path = lambda url: "/tmp/x.wav"

    async def releaser():
        await asyncio.sleep(0.05)
        release.set()

    result, _ = await asyncio.wait_for(
        asyncio.gather(agent.transcribe_audio("file:///x.wav"), releaser()),
        timeout=5,
    )
    assert result.text == "hi"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestModeRankings:
    """Each search mode ranks with the rank profile the audio profile's schema
    declares for it."""

    def _agent(self, profile: str, schema: str) -> AudioAnalysisAgent:
        return AudioAnalysisAgent(
            deps=AudioAnalysisDeps(
                tenant_id="test_tenant",
                vespa_endpoint="http://localhost:8080",
                audio_profile=profile,
                audio_schema=schema,
                acoustic_service="clap_embed",
                config_manager=_in_memory_config_manager(),
                schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
            )
        )

    @pytest.mark.parametrize(
        ("profile", "schema", "semantic"),
        [
            (
                "audio_clap_embeddinggemma2",
                "audio_clap_embeddinggemma2",
                "semantic_float",
            ),
            ("audio_clap_semantic", "audio_content", "phased_semantic"),
        ],
    )
    def test_the_modes_of_a_shipped_transcript_profile(self, profile, schema, semantic):
        agent = self._agent(profile, schema)

        assert {
            mode: agent._mode_ranking(mode)
            for mode in ("semantic", "transcript", "hybrid", "acoustic")
        } == {
            "semantic": semantic,
            "transcript": "transcript_search",
            "hybrid": "hybrid_semantic_bm25",
            "acoustic": "acoustic_similarity",
        }

    def test_a_mode_the_schema_has_no_ranking_for_is_refused(self):
        agent = self._agent("audio_embeddinggemma2", "audio_embeddinggemma2")

        with pytest.raises(ValueError) as refused:
            agent._mode_ranking("semantic")

        assert str(refused.value) == (
            "Audio search mode 'semantic' ranks with 'phased_semantic' or "
            "'semantic_float', which profile 'audio_embeddinggemma2' (schema "
            "'audio_embeddinggemma2') does not declare; its modes: "
            "['acoustic', 'transcript']"
        )

    @pytest.mark.asyncio
    async def test_a_semantic_search_names_the_schemas_own_ranking(self):
        agent = self._agent("audio_clap_embeddinggemma2", "audio_clap_embeddinggemma2")
        backend = MagicMock()
        backend.search = MagicMock(return_value=[])
        agent._get_backend = MagicMock(return_value=backend)

        assert await agent.search_audio("radium", search_mode="semantic", limit=3) == []

        backend.search.assert_called_once_with(
            {
                "query": "radium",
                "type": "audio",
                "profile": "audio_clap_embeddinggemma2",
                "strategy": "semantic_float",
                "tenant_id": "test_tenant",
                "top_k": 3,
            }
        )
