#!/usr/bin/env python3
"""
Audio Processor - Pluggable audio transcription.

Transcribes audio from videos using Whisper. Two modes:

- Remote (default in production): when ``endpoint`` is set, POSTs the
  audio multipart to the vLLM Whisper pod's OpenAI-compatible
  ``/v1/audio/transcriptions`` endpoint, one request per chunk of at most
  30 s (``cogniverse_core.common.models.whisper_transcription``). The pod
  owns model selection via its ``--model`` arg. The voice detector at
  ``voice_endpoint`` hears every chunk first; one with no voice is not sent.
  A transcript names the detector rule it was made under (``voice_rule``) and
  is cached under it.
- Local: loads ``openai-whisper`` in-process. Requires the
  ``cogniverse-runtime[whisper-local]`` extra; useful only for offline
  dev hosts without a cluster ASR sidecar.
"""

import asyncio
import json
import logging
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from cogniverse_core.common.models.voice_detection import (
    VoiceDetectionError,
    VoiceRuleError,
    remote_voice_detector,
    voice_detection_rule,
)
from cogniverse_core.common.models.whisper_transcription import (
    AudioChunk,
    ChunkTranscript,
    lenient_chunk_answer,
    pcm16_wav_samples,
    response_format,
    sampling_fields,
    transcribe_in_chunks,
)
from cogniverse_core.ingestion.exceptions import ContentProcessingError
from cogniverse_foundation.config.inference_auth import endpoint_root, inference_headers

from ..processor_base import BaseProcessor
from .served_model import resolve_served_model_id

REMOTE_TRANSCRIBE_TIMEOUT_SECONDS = 600.0

# The remote ASR endpoint is the Whisper deployment; its cold-start budget
# bounds model-id discovery.
_ASR_INFERENCE_SERVICE = "vllm_asr"


class AudioProcessor(BaseProcessor):
    """Handles audio transcription from videos."""

    PROCESSOR_NAME = "audio"

    def __init__(
        self,
        logger: logging.Logger,
        model: str = "base",
        language: str = "auto",
        endpoint: str | None = None,
        voice_endpoint: str | None = None,
    ):
        """
        Initialize audio processor.

        Args:
            logger: Logger instance
            model: Whisper model to use (local mode only; remote pod owns its
                model selection via the ``MODEL_NAME`` env var)
            language: Language for transcription (auto for detection)
            endpoint: When set, the processor runs in remote mode and POSTs
                audio multipart to ``{endpoint}/v1/audio/transcriptions``
                instead of loading Whisper locally.
            voice_endpoint: The voice detector remote mode asks about every
                chunk (``{voice_endpoint}/detect/voice``); required with
                ``endpoint`` and refused without it.

        Raises:
            ValueError: one of ``endpoint`` and ``voice_endpoint`` is set
                without the other.
        """
        super().__init__(logger)
        if endpoint and not voice_endpoint:
            raise ValueError(
                f"Remote transcription at {endpoint} needs a voice detector: "
                "set inference_services.voice_detection on the profile"
            )
        if voice_endpoint and not endpoint:
            raise ValueError(
                f"The voice detector at {voice_endpoint} is asked by remote "
                "transcription only: set inference_services.transcription on "
                "the profile"
            )
        self.model = model
        self.language = language
        self.endpoint = endpoint
        self.voice_endpoint = voice_endpoint
        self._whisper = None

    @classmethod
    def from_config(
        cls, config: dict[str, Any], logger: logging.Logger
    ) -> "AudioProcessor":
        """Create audio processor from configuration."""
        return cls(
            logger=logger,
            model=config.get("model", "base"),
            language=config.get("language", "auto"),
            endpoint=config.get("endpoint"),
            voice_endpoint=config.get("voice_endpoint"),
        )

    def auth_headers(self) -> Mapping[str, str]:
        """Authorization for the remote endpoint, empty when in-cluster.

        The ASR endpoint follows the chat models off-cluster, and a Modal
        endpoint rejects unauthenticated calls with 401.
        """
        return inference_headers(endpoint_root(self.endpoint))

    def voice_rule(self, video_path: Path) -> str | None:
        """The rule the voice detector answers under now; ``None`` in local
        mode, which asks no detector.

        Raises:
            ContentProcessingError: the detector named no rule (stage
                ``voice_detection``).
        """
        if not self.voice_endpoint:
            return None
        try:
            return voice_detection_rule(
                self.voice_endpoint,
                inference_headers(endpoint_root(self.voice_endpoint)),
            )
        except VoiceRuleError as e:
            self.logger.error(f"   ❌ Voice detection failed: {e}")
            raise ContentProcessingError(
                str(e),
                content_path=video_path,
                stage="voice_detection",
                original_type=type(e).__name__,
            ) from e

    def transcript_cache_key(self, voice_rule: str | None) -> dict[str, Any]:
        """What a transcript made under ``voice_rule`` is cached under, beside
        its audio."""
        return {
            "model_size": self.model,
            "language": None if self.language in (None, "", "auto") else self.language,
            "voice_rule": voice_rule,
        }

    def _load_whisper(self):
        """Lazy load Whisper model."""
        if self._whisper is None:
            try:
                import whisper  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "openai-whisper is not installed. Either install the "
                    "in-process audio extra (`pip install "
                    "cogniverse-runtime[whisper-local]`) or pass `endpoint=` "
                    "so AudioProcessor POSTs to the vLLM ASR sidecar instead."
                ) from exc

            try:
                self.logger.info(f"Loading Whisper model: {self.model}")
                # Map our model names to actual Whisper model names
                model_map = {
                    "whisper-large-v3": "large-v3",
                    "whisper-large-v2": "large-v2",
                    "whisper-medium": "medium",
                    "whisper-small": "small",
                    "whisper-base": "base",
                    "whisper-tiny": "tiny",
                }
                whisper_model_name = model_map.get(self.model, self.model)
                from cogniverse_core.common.models import model_load_lock

                with model_load_lock:
                    self._whisper = whisper.load_model(whisper_model_name)
                self.logger.info(f"   ✅ Whisper model loaded: {whisper_model_name}")
            except Exception as e:
                self.logger.error(f"Failed to load Whisper model: {e}")
                raise

    def transcribe_audio(
        self, video_path: Path, output_dir: Path = None, cache=None
    ) -> dict[str, Any]:
        """Transcribe audio from video.

        A container with no audio stream yields an empty transcript. The
        transcript's ``voice_rule`` is the detector rule asked before the
        first chunk, or every rule involved joined by ``+`` when a chunk was
        answered under another one; ``None`` in local mode.
        ``cache`` is a ``PipelineArtifactCache``: a hit under the detector's
        rule returns the stored transcript without asking ASR, a miss stores
        the new transcript under its ``voice_rule``. The cache's coroutines
        run to completion here, so this is called from a thread with no
        running event loop (the pipeline calls it through
        ``asyncio.to_thread``).

        Raises:
            ContentProcessingError: transcription failed (stage
                ``transcription``) or the voice detector named no rule or gave
                no answer for a chunk (stage ``voice_detection``); nothing is
                written or cached.
            CacheBackendError: the cache failed its read; ASR is not asked.
        """
        self.logger.info(f"🎤 Transcribing audio from: {video_path.name}")

        video_id = video_path.stem
        voice_rule = self.voice_rule(video_path)

        if cache is not None:
            cached_transcript = asyncio.run(
                cache.get_transcript(
                    str(video_path), **self.transcript_cache_key(voice_rule)
                )
            )
            if cached_transcript is not None:
                self.logger.info(f"✅ Using cached transcript for {video_path.name}")
                return cached_transcript

        # Use OutputManager for consistent directory structure
        if output_dir is None:
            from cogniverse_core.common.utils.output_manager import get_output_manager

            output_manager = get_output_manager()
            transcript_file = (
                output_manager.get_processing_dir("transcripts")
                / f"{video_id}_transcript.json"
            )
        else:
            # For testing - should migrate tests to use OutputManager
            transcript_file = output_dir / "transcripts" / f"{video_id}_transcript.json"

        transcript_file.parent.mkdir(parents=True, exist_ok=True)

        start_time = time.time()

        try:
            if not self._has_audio_stream(video_path):
                self.logger.info(f"   🔇 No audio stream in {video_path.name}")
                transcript_data = self._silent_transcript(
                    video_path, video_id, voice_rule
                )
            elif self.endpoint:
                transcript_data = self._transcribe_remote(
                    video_path, video_id, voice_rule
                )
            else:
                self._load_whisper()
                transcript_data = self._transcribe_local(video_path, video_id)

            transcription_time = time.time() - start_time
            transcript_data["transcription_time"] = transcription_time
            segments = transcript_data.get("segments", [])

            # Save transcript to file
            with open(transcript_file, "w", encoding="utf-8") as f:
                json.dump(transcript_data, f, indent=2, ensure_ascii=False)

        except VoiceDetectionError as e:
            self.logger.error(f"   ❌ Voice detection failed: {e}")
            raise ContentProcessingError(
                str(e),
                content_path=video_path,
                stage="voice_detection",
                original_type=type(e).__name__,
            ) from e
        except Exception as e:
            self.logger.error(f"   ❌ Audio transcription failed: {e}")
            raise ContentProcessingError(
                str(e),
                content_path=video_path,
                stage="transcription",
                original_type=type(e).__name__,
            ) from e

        if cache is not None:
            asyncio.run(
                cache.set_transcript(
                    str(video_path),
                    transcript_data,
                    **self.transcript_cache_key(transcript_data["voice_rule"]),
                )
            )

        self.logger.info(
            f"   ✅ Audio transcribed in {transcription_time:.2f}s ({len(segments)} segments)"
        )
        return transcript_data

    @staticmethod
    def _has_audio_stream(video_path: Path) -> bool:
        """Whether the container carries an audio stream.

        A container with none has nothing to transcribe on either branch,
        which is a complete transcript rather than a transcription failure.
        """
        import av

        container = av.open(str(video_path))
        try:
            return any(stream.type == "audio" for stream in container.streams)
        finally:
            container.close()

    @staticmethod
    def _silent_transcript(
        video_path: Path, video_id: str, voice_rule: str | None
    ) -> dict[str, Any]:
        """The transcript of a container with no audio stream."""
        return {
            "video_id": video_id,
            "video_path": str(video_path),
            "full_text": "",
            "segments": [],
            "voice_rule": voice_rule,
        }

    def _transcribe_local(self, video_path: Path, video_id: str) -> dict[str, Any]:
        """Run transcription via the in-process openai-whisper model."""
        options = {
            "language": None if self.language == "auto" else self.language,
            "task": "transcribe",
        }
        result = self._whisper.transcribe(str(video_path), **options)

        segments = [
            {
                "start": segment.get("start", 0.0),
                "end": segment.get("end", 0.0),
                "text": segment.get("text", "").strip(),
            }
            for segment in result.get("segments", [])
        ]

        return {
            "video_id": video_id,
            "video_path": str(video_path),
            "model": self.model,
            "language": result.get("language", "unknown"),
            "duration": result.get("duration", 0.0),
            "full_text": result.get("text", "").strip(),
            "segments": segments,
            "voice_rule": None,
        }

    @staticmethod
    def _extract_audio_wav(video_path: Path) -> bytes:
        """Extract the audio stream from ``video_path`` and return it as
        16 kHz mono PCM WAV bytes.

        Required because vLLM's Whisper endpoint rejects MP4 / MKV
        containers (it expects pure audio in the OpenAI-Whisper-expected
        16 kHz mono format). pyav decodes the source container and
        resamples on the fly without a temp file.
        """
        import io

        import av

        container = av.open(str(video_path))
        in_stream = next((s for s in container.streams if s.type == "audio"), None)
        if in_stream is None:
            container.close()
            raise ValueError(f"{video_path}: no audio stream present")

        buf = io.BytesIO()
        out = av.open(buf, "w", format="wav")
        out_stream = out.add_stream("pcm_s16le", rate=16000)
        out_stream.layout = "mono"
        resampler = av.audio.resampler.AudioResampler(
            format=out_stream.format, layout=out_stream.layout, rate=16000
        )

        try:
            for frame in container.decode(in_stream):
                for resampled in resampler.resample(frame):
                    for packet in out_stream.encode(resampled):
                        out.mux(packet)
            for packet in out_stream.encode():
                out.mux(packet)
        finally:
            out.close()
            container.close()

        return buf.getvalue()

    def _transcribe_remote(
        self, video_path: Path, video_id: str, voice_rule: str
    ) -> dict[str, Any]:
        """POST audio to the vLLM Whisper sidecar's
        ``/v1/audio/transcriptions`` endpoint and return the parsed
        transcript with per-segment timestamps.

        vLLM's Whisper endpoint rejects raw video containers ("Invalid
        or unsupported audio file") and requires 16 kHz mono PCM. We
        extract the audio stream via pyav and resample on the fly, ask the
        voice detector about each chunk of at most 30 s, and send each chunk
        it hears a voice in with timestamps and, unless the timed segments
        reach its end, without. A clear-speech chunk whose untimed text keeps
        coming back empty raises ``EmptyTranscriptError``. One that keeps
        coming back as a repetition loop, and a faint-voice chunk with no
        usable answer, is left out of the transcript and listed under
        ``dropped_chunks``, as is a chunk judged not speech; when every chunk
        sent came back unusable and one of them was clear speech,
        ``GarbledTranscriptError`` is raised. ``voice_rule`` is the rule the
        detector named before the first chunk.
        """

        import requests

        url = f"{self.endpoint.rstrip('/')}/v1/audio/transcriptions"
        headers = self.auth_headers()
        samples = pcm16_wav_samples(self._extract_audio_wav(video_path))
        served = resolve_served_model_id(
            f"{self.endpoint.rstrip('/')}/v1",
            service_name=_ASR_INFERENCE_SERVICE,
            headers=headers,
            logger=self.logger,
        )

        def transcribe_chunk(
            chunk: AudioChunk,
            language: str | None,
            timestamps: bool,
            temperature: float,
        ) -> ChunkTranscript:
            audio_bytes = chunk.wav()
            data: dict[str, Any] = {
                "model": served,
                "response_format": response_format(timestamps),
                **sampling_fields(temperature),
            }
            if language:
                data["language"] = language
            self.logger.info(
                f"🛰️  POST {url}  (chunk {chunk.index}, "
                f"{len(audio_bytes) / 1024:.1f} KiB audio)"
            )
            resp = requests.post(
                url,
                data=data,
                files={"file": (f"{video_id}.wav", audio_bytes, "audio/wav")},
                headers=headers,
                timeout=REMOTE_TRANSCRIBE_TIMEOUT_SECONDS,
            )
            resp.raise_for_status()
            return lenient_chunk_answer(resp.json(), chunk)

        detect_voice = remote_voice_detector(
            self.voice_endpoint,
            inference_headers(endpoint_root(self.voice_endpoint)),
        )
        transcript = transcribe_in_chunks(
            samples,
            transcribe_chunk,
            detect_voice,
            language=None if self.language in (None, "", "auto") else self.language,
            source=str(video_path),
            logger=self.logger,
            drop_garbled=True,
        )
        rules = sorted(detect_voice.rules | {voice_rule})
        if rules != [voice_rule]:
            self.logger.warning(
                f"{video_path}: the voice detector's rule changed during the "
                f"transcript ({', '.join(rules)}); no later lookup reads it "
                "from the cache"
            )
        return {
            "video_id": video_id,
            "video_path": str(video_path),
            "model": served,
            **transcript,
            "voice_rule": "+".join(rules),
        }

    def process(
        self, video_path: Path, output_dir: Path = None, **kwargs
    ) -> dict[str, Any]:
        """Process video by transcribing audio."""
        cache = kwargs.get("cache")
        return self.transcribe_audio(video_path, output_dir, cache)

    def cleanup(self):
        """Clean up Whisper model."""
        if self._whisper is not None:
            del self._whisper
            self._whisper = None
