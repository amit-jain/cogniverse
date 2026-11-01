"""AudioTranscriber lives in core and writes the transcript it returns.

The Whisper model is a stand-in: no model runs on the test host.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cogniverse_core.common.models.audio_transcriber import AudioTranscriber

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


class _Model:
    def __init__(self):
        self.paths = []

    def transcribe(self, path):
        self.paths.append(path)
        segments = [
            SimpleNamespace(
                id=0,
                start=0.0,
                end=1.5,
                text=" hello there ",
                avg_logprob=-0.2,
                no_speech_prob=0.01,
            ),
            SimpleNamespace(
                id=1,
                start=1.5,
                end=3.0,
                text="general kenobi",
                avg_logprob=-0.3,
                no_speech_prob=0.02,
            ),
        ]
        info = SimpleNamespace(language="en", language_probability=0.98, duration=3.0)
        return iter(segments), info


def test_transcript_is_returned_and_written_under_the_output_dir(tmp_path):
    transcriber = AudioTranscriber(model_size="base", device="cpu")
    model = _Model()
    transcriber._model = model
    video = Path("/videos/clip_42.mp4")

    result = transcriber.transcribe_audio(video, output_dir=tmp_path)

    expected_segments = [
        {
            "id": 0,
            "start": 0.0,
            "end": 1.5,
            "text": "hello there",
            "avg_logprob": -0.2,
            "no_speech_prob": 0.01,
        },
        {
            "id": 1,
            "start": 1.5,
            "end": 3.0,
            "text": "general kenobi",
            "avg_logprob": -0.3,
            "no_speech_prob": 0.02,
        },
    ]
    stable = {
        k: v
        for k, v in result.items()
        if k not in ("processing_time_seconds", "created_at")
    }
    assert stable == {
        "video_id": "clip_42",
        "video_path": "/videos/clip_42.mp4",
        "language": "en",
        "language_probability": 0.98,
        "duration": 3.0,
        "segments": expected_segments,
        "full_text": "hello there general kenobi",
    }
    assert model.paths == ["/videos/clip_42.mp4"]
    written = json.loads((tmp_path / "transcripts" / "clip_42.json").read_text())
    assert written == result


def test_the_audio_agent_uses_the_core_transcriber():
    from cogniverse_agents import audio_analysis_agent

    assert audio_analysis_agent.AudioTranscriber is AudioTranscriber
