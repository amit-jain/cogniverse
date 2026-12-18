"""Remote vLLM ASR: end-to-end behaviour of the chunked Whisper client.

``AudioProcessor`` (remote endpoint mode) runs against the cluster's
``vllm_asr`` (whisper-large-v3-turbo on vLLM ROCm), resolved through
``remote_inference``; no model starts locally. That server's decode varies from
run to run (about one answer in ten differs from the most common one), so the
tests against it pin what holds on every run: the request contract, chunk
bounds, and the retry and failure paths a proxy forces by rewriting chosen
answers (HTTP 200 with an empty transcript, or a repetition loop). Exact
transcripts and request sequences are pinned on raw answers recorded from that
server and replayed by a test-owned HTTP server.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import threading
import wave
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import requests

from cogniverse_core.common.models.whisper_transcription import (
    FALLBACK_TEMPERATURES,
    LOOP_BREAKING_TEMPERATURE,
    REPEATED_SPEECH_AGREEMENT,
    TRANSCRIBE_ATTEMPTS,
    EmptyTranscriptError,
    compression_ratio,
    pcm16_wav_samples,
    reaches_chunk_end,
    response_format,
    split_for_whisper,
    word_agreement,
)
from cogniverse_core.ingestion.exceptions import ContentProcessingError
from cogniverse_foundation.inference_specs import (
    VLLM_IMAGE_TAG,
    get_inference_service_spec,
)
from cogniverse_runtime.ingestion.processors.audio_processor import AudioProcessor
from tests.utils.voice_detection_http import ScriptedVoiceDetector

pytestmark = [
    pytest.mark.requires_docker,
    pytest.mark.requires_models,
    pytest.mark.slow,
    pytest.mark.integration,
    pytest.mark.skipif(
        shutil.which("docker") is None,
        reason="docker CLI not installed",
    ),
]


@pytest.fixture(scope="module")
def vllm_asr_url(remote_inference):
    return remote_inference.resolve("vllm_asr").base_url


@pytest.fixture(scope="module")
def voice_url(remote_inference):
    """The cluster's voice detector, on its sound-embedding pod."""
    return remote_inference.resolve("clap_embed").base_url


@pytest.fixture
def replayed_voice():
    """Hears clear speech in every chunk, as the cluster's detector does in
    the narrated clip the recorded answers are of."""
    with ScriptedVoiceDetector() as running:
        yield running.url


def _silent_wav(path, seconds: float = 1.0, sample_rate: int = 16000) -> None:
    samples = np.zeros(int(sample_rate * seconds), dtype=np.int16)
    with wave.open(str(path), "w") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(samples.tobytes())


def test_silence_is_heard_as_no_voice_and_never_sent_to_the_cluster(
    vllm_asr_url, voice_url, tmp_path
):
    audio_path = tmp_path / "silence.wav"
    _silent_wav(audio_path, seconds=1.0)
    (chunk,) = split_for_whisper(
        pcm16_wav_samples(AudioProcessor._extract_audio_wav(audio_path))
    )

    with _Server([chunk], upstream=vllm_asr_url) as server:
        transcript = AudioProcessor(
            logging.getLogger("test"),
            model=MODEL,
            language="en",
            endpoint=server.url,
            voice_endpoint=voice_url,
        ).transcribe_audio(audio_path, output_dir=tmp_path)

    assert server.requests == []
    assert transcript["voice_chunks"] == [
        {"chunk_index": 0, "start_s": 0.0, "end_s": 1.0, "heard": "none"}
    ]
    assert {
        k: v
        for k, v in transcript.items()
        if k not in ("transcription_time", "voice_chunks")
    } == {
        "video_id": "silence",
        "video_path": str(audio_path),
        "model": MODEL,
        "language": "en",
        "duration": 1.0,
        "full_text": "",
        "segments": [],
        "dropped_chunks": [],
    }
    written = tmp_path / "transcripts" / "silence_transcript.json"
    assert list((tmp_path / "transcripts").iterdir()) == [written]
    assert json.loads(written.read_text()) == transcript


# 126 s of English speech: five chunks.
SPEECH_CLIP = (
    Path(__file__).resolve().parents[3]
    / "data"
    / "testset"
    / "evaluation"
    / "sample_videos"
    / "v_-IMXSEIabMM.mp4"
)
MODEL = get_inference_service_spec("vllm_asr").model_id
# A decode loop takes a different shape each time it is sampled: one loop per
# fallback temperature, no two on the same phrase.
LOOPS = {
    temperature: f" {phrase}" * 60
    for temperature, phrase in zip(
        FALLBACK_TEMPERATURES,
        ("Over and over.", "Again.", "Round we go.", "Once more.", "And then.", "So."),
        strict=True,
    )
}
V, J = "verbose_json", "json"
RECORDED = Path(__file__).parent / "fixtures" / "vllm_asr_cluster_speech_answers.json"


NIGHTLY_TRANSCRIPT = (
    "When a big snowstorm strikes, at some point we're going to have to dig out "
    "from under it. But snow shoveling injuries land thousands of people in the "
    "emergency room each year. And 96% of them happen at home. Dr. James Souto is "
    "an emergency room doctor at Cleveland Clinic. He says common injuries occur "
    "as the result of a slip and fall. Slipping and falling, hitting your hand, "
    "causing an injury, a break, a fracture, but at least you're protecting your "
    "hands. that's the most important. Sacrificing a limb hurting your hand and "
    "saving your head because having your head hit the ice, especially when it "
    "comes to black ice and getting a subdural hematoma, blood inside the brain, "
    "can be devastating for a lot of people. Sprains, strains and fractures are "
    "always near the top of the list of snow shoveling related injuries. They're "
    "usually caused by slipping and twisting. Overexertion is also considered a "
    "common cause for for emergency room visits after snow shoveling. It can cause "
    "dehydration, fatigue and in some cases, heart attack. If you can do something "
    "that's light, moderate activity, doesn't get yourself huffing and puffing too "
    "much, that's fine. But if you have a heart problem, high blood pressure, "
    "chronic back problems, those are things that it would be best deferred to "
    "somebody else to do for you. You're also at an increased risk for lower back "
    "injuries when you're shoveling. They're usually caused when you try to lift "
    "too much snow. or you lift it improperly. And lots of people end up in the ER "
    "after being hit by a shovel, usually after slipping. Dr. Souto says the other "
    "thing to remember is to dress properly to prevent hypothermia. Dress in "
    "layers. And as you start getting heated up, you take the top layer off to "
    "cool off a little bit. If you're going to be out there for a long time, you "
    "start to break a sweat, then you calm down. The sweat wets your clothes, the "
    "clothes stay wet, now they get cold and that's how you become hypothermic. "
    "Dr. Souto says to take frequent breaks and be sure to have proper footwear to "
    "prevent slipping."
)


def _processor(endpoint: str, voice_endpoint: str) -> AudioProcessor:
    return AudioProcessor(
        logging.getLogger("test"),
        model=MODEL,
        language="auto",
        endpoint=endpoint,
        voice_endpoint=voice_endpoint,
    )


@pytest.fixture(scope="module")
def speech_chunks():
    return split_for_whisper(
        pcm16_wav_samples(AudioProcessor._extract_audio_wav(SPEECH_CLIP))
    )


def _chunk_of(raw: bytes, chunks) -> int:
    audio = raw[raw.index(b"RIFF") : raw.rindex(b"\r\n--")]
    for chunk in chunks:
        if chunk.wav() == audio:
            return chunk.index
    raise AssertionError("a request carried audio that is no chunk of the clip")


_FIELD = re.compile(
    rb'name="(response_format|temperature|language)"\r\n\r\n([^\r]*)\r\n'
)


class _Server:
    """A test-owned HTTP server in front of the transcription endpoint.

    Each transcription request is recorded as ``(chunk, response_format,
    temperature)`` with its language and answer. ``answer(chunk, fields)``
    gives the body to return, or ``None`` to forward to ``upstream``;
    ``rewrite(chunk, fields)`` gives replacement text for a forwarded answer
    (its segments are emptied), or ``None`` to keep it.
    """

    def __init__(
        self,
        chunks,
        upstream: str | None = None,
        answer=lambda chunk, fields: None,
        rewrite=lambda chunk, fields: None,
    ) -> None:
        self.requests: list[tuple[int, str, float]] = []
        self.languages: list[str | None] = []
        self.answers: list[dict] = []
        self.lock = threading.Lock()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status: int, content: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)

            def do_GET(self):
                if upstream is None:
                    self._send(200, json.dumps({"data": [{"id": MODEL}]}).encode())
                    return
                response = requests.get(upstream + self.path, timeout=600)
                self._send(response.status_code, response.content)

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                fields = {
                    key.decode(): value.decode() for key, value in _FIELD.findall(raw)
                }
                chunk = _chunk_of(raw, chunks)
                body = answer(chunk, fields)
                if body is None:
                    response = requests.post(
                        upstream + self.path,
                        data=raw,
                        headers={"Content-Type": self.headers["Content-Type"]},
                        timeout=600,
                    )
                    response.raise_for_status()
                    body = response.json()
                    text = rewrite(chunk, fields)
                    if text is not None:
                        body = dict(body, text=text)
                        if "segments" in body:
                            body["segments"] = []
                with server.lock:
                    server.requests.append(
                        (chunk, fields["response_format"], float(fields["temperature"]))
                    )
                    server.languages.append(fields.get("language"))
                    server.answers.append(body)
                self._send(200, json.dumps(body).encode())

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_port}"

    def of_chunk(self, index: int) -> list[tuple[str, float]]:
        return [(fmt, t) for chunk, fmt, t in self.requests if chunk == index]

    def answers_of(self, index: int, fmt: str) -> list[dict]:
        return [
            answer
            for (chunk, sent, _), answer in zip(self.requests, self.answers)
            if (chunk, sent) == (index, fmt)
        ]

    def __enter__(self) -> "_Server":
        self.thread.start()
        return self

    def __exit__(self, *args) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def _recorded() -> dict:
    return json.loads(RECORDED.read_text())


def _replay(server: str):
    """Serve ``server``'s recorded answer for each chunk, format and temperature."""
    answers = {
        (a["chunk"], a["response_format"], a["temperature"]): a["body"]
        for a in _recorded()["answers"]
        if a["server"] == server
    }

    def answer(chunk: int, fields: dict) -> dict:
        key = (chunk, fields["response_format"], float(fields["temperature"]))
        if key not in answers:
            raise AssertionError(f"no {server} answer for chunk {chunk} {fields}")
        return answers[key]

    return answer


# The v0.23 server's decode varied from run to run; its recorded answers keep
# the partial timed answer and json loops the nightly server no longer gives.
_replayed = _replay("live")


def test_the_recorded_cluster_answers_keep_their_shape(speech_chunks):
    recorded = _recorded()
    assert (recorded["servers"], recorded["clip"]) == (
        {
            "live": {
                "image": "vllm/vllm-openai-rocm:v0.23.0",
                "model": MODEL,
                "recorded": "2026-10-04",
            },
            "live-nightly": {
                "image": f"vllm/vllm-openai-rocm:{VLLM_IMAGE_TAG}",
                "model": MODEL,
                "recorded": "2026-10-21",
            },
        },
        SPEECH_CLIP.name,
    )
    for server in recorded["servers"]:
        answers = [a for a in recorded["answers"] if a["server"] == server]
        assert sorted(
            (a["chunk"], a["response_format"], a["temperature"]) for a in answers
        ) == sorted(
            (chunk.index, fmt, t)
            for chunk in speech_chunks
            for fmt in (response_format(True), response_format(False))
            for t in FALLBACK_TEMPERATURES
        ), server
        assert {
            (a["chunk"], a["chunk_start_s"], a["chunk_len_s"]) for a in answers
        } == {
            (chunk.index, chunk.start_s, round(chunk.end_s - chunk.start_s, 3))
            for chunk in speech_chunks
        }, server
    timed = frozenset({"duration", "language", "segments", "text", "words"})
    untimed = frozenset({"text", "usage"})
    # The nightly server reports a timed answer's duration as a number.
    assert {
        (
            a["server"],
            a["response_format"],
            frozenset(a["body"]),
            type(a["body"].get("duration")).__name__,
        )
        for a in recorded["answers"]
    } == {
        (server, response_format(True), timed, duration)
        for server, duration in (("live", "str"), ("live-nightly", "float"))
    } | {
        (server, response_format(False), untimed, "NoneType")
        for server in ("live", "live-nightly")
    }


def test_the_nightly_answers_replayed_transcribe_the_clip_from_its_timed_answers(
    speech_chunks, replayed_voice, tmp_path
):
    # Recorded from the nightly cluster server: the timed answers of chunks 0-3
    # reach their chunk's end, so only chunk 4 (timed to 5.84 of 8.29 s) is
    # asked again without timestamps, and chunk 3's looping json answers are
    # never asked for.
    with _Server(speech_chunks, answer=_replay("live-nightly")) as server:
        transcript = _processor(server.url, replayed_voice).transcribe_audio(
            SPEECH_CLIP, tmp_path
        )

    assert "error" not in transcript, transcript.get("error")
    assert server.requests == [
        (0, V, 0.0),
        (1, V, 0.0),
        (2, V, 0.0),
        (3, V, 0.0),
        (4, V, 0.0),
        (4, J, 0.0),
    ]
    assert server.languages == [None] + ["en"] * 5
    assert transcript["dropped_chunks"] == []
    assert [
        (round(s["start"], 2), round(s["end"], 2)) for s in transcript["segments"]
    ] == [
        (0.0, 29.8),
        (29.8, 36.8),
        (36.8, 41.8),
        (41.8, 46.8),
        (46.8, 52.8),
        (52.8, 58.8),
        (58.8, 61.8),
        (61.8, 66.56),
        (66.56, 70.86),
        (70.86, 72.86),
        (72.86, 77.58),
        (77.58, 81.72),
        (81.72, 85.84),
        (85.84, 88.6),
        (88.6, 95.6),
        (95.6, 101.6),
        (101.6, 107.6),
        (107.6, 111.6),
        (111.6, 118.1),
        (118.1, 123.94),
    ]
    assert transcript["full_text"] == NIGHTLY_TRANSCRIPT


def test_a_partial_timed_answer_and_json_loops_replayed_keep_every_word(
    speech_chunks, replayed_voice, tmp_path, caplog
):
    # Recorded at temperature 0 from the cluster: chunk 3's timed answer stops
    # at 23.0 of 29.5 s, and its json answer loops at 0.0, 0.2 and 0.4. The
    # answer at 0.6 is kept once those at 0.8 and 1.0 are compared: neither
    # repeats the loop, and the one at 0.8 says what the one at 0.6 says.
    with (
        _Server(speech_chunks, answer=_replayed) as server,
        caplog.at_level(logging.WARNING, logger="test"),
    ):
        transcript = _processor(server.url, replayed_voice).transcribe_audio(
            SPEECH_CLIP, tmp_path
        )

    assert "error" not in transcript, transcript.get("error")
    third = speech_chunks[3]
    assert [
        record.getMessage()
        for record in caplog.records
        if "no answer repeats it" in record.getMessage()
    ] == [
        f"{SPEECH_CLIP}: chunk 3 ({third.start_s:.2f}-{third.end_s:.2f}s) looped "
        "at temperature 0.0 and no answer repeats it: kept the answer at "
        "temperature 0.6, which an answer at a loop-breaking temperature agrees "
        "with"
    ]
    assert server.requests == [
        (0, V, 0.0),
        (1, V, 0.0),
        (2, V, 0.0),
        (3, V, 0.0),
        (3, J, 0.0),
        (3, J, 0.2),
        (3, J, 0.4),
        (3, J, 0.6),
        (3, J, 0.8),
        (3, J, 1.0),
        (4, V, 0.0),
        (4, J, 0.0),
    ]
    assert server.languages == [None] + ["en"] * 11
    loops = [answer["text"] for answer in server.answers_of(3, J)[:3]]
    assert [compression_ratio(text) > 2.4 for text in loops] == [True] * 3
    chunk_3 = [
        segment
        for segment in transcript["segments"]
        if third.start_s <= segment["start"] < third.end_s
    ]
    # The json answer at 0.6 has the words the timed answer stopped before;
    # they take the rest of the chunk.
    assert [(round(s["start"], 2), round(s["end"], 2)) for s in chunk_3] == [
        (88.6, 95.6),
        (95.6, 101.6),
        (101.6, 107.6),
        (107.6, 111.6),
        (111.6, 118.1),
    ]
    assert chunk_3[-1]["text"] == (
        "The sweat wets your clothes, the clothes stay wet. Now they get cold, and "
        "that's how you become hypothermic."
    )
    assert "hypothermic" not in " ".join(a["text"] for a in server.answers_of(3, V))
    assert transcript["full_text"] == " ".join(
        s["text"] for s in transcript["segments"]
    )


def test_concurrent_transcriptions_through_one_processor_match_a_lone_one(
    speech_chunks, replayed_voice, tmp_path
):
    with _Server(speech_chunks, answer=_replayed) as server:
        alone = _processor(server.url, replayed_voice).transcribe_audio(
            SPEECH_CLIP, tmp_path / "alone"
        )
        processor = _processor(server.url, replayed_voice)
        ready = threading.Barrier(3)

        def run(index: int) -> dict:
            ready.wait(timeout=30)
            return processor.transcribe_audio(SPEECH_CLIP, tmp_path / f"run{index}")

        with ThreadPoolExecutor(max_workers=3) as pool:
            together = list(pool.map(run, range(3)))

    assert "error" not in alone, alone.get("error")
    assert len(server.requests) == 48
    assert sorted(server.requests) == sorted(server.requests[:12] * 4)
    for transcript in together:
        assert {
            key: transcript[key] for key in transcript if key != "transcription_time"
        } == {key: alone[key] for key in alone if key != "transcription_time"}


def test_every_chunk_follows_the_request_contract_on_the_cluster(
    vllm_asr_url, voice_url, speech_chunks, tmp_path
):
    with _Server(speech_chunks, upstream=vllm_asr_url) as server:
        transcript = _processor(server.url, voice_url).transcribe_audio(
            SPEECH_CLIP, tmp_path
        )

    assert "error" not in transcript, transcript.get("error")
    # The cluster's detector hears the narration as clear speech throughout.
    assert transcript["voice_chunks"] == [
        {
            "chunk_index": chunk.index,
            "start_s": chunk.start_s,
            "end_s": chunk.end_s,
            "heard": "speech",
        }
        for chunk in speech_chunks
    ]
    assert server.languages[0] is None
    assert set(server.languages[1:]) == {"en"}
    for chunk in speech_chunks:
        sent = server.of_chunk(chunk.index)
        timed = server.answers_of(chunk.index, V)
        duration = len(chunk.samples) / 16000
        usable_to_end = [
            compression_ratio(a["text"]) <= 2.4
            and bool(a["text"].strip())
            and reaches_chunk_end(a["segments"], duration)
            for a in timed
        ]
        # Timed first; json only while no usable timed answer runs to the end.
        assert sent[0] == (V, 0.0)
        assert ((J, 0.0) in sent) == (not usable_to_end[0])
        assert [t for fmt, t in sent if fmt == V] == list(
            FALLBACK_TEMPERATURES[: len(timed)]
        )
        inside = [
            s
            for s in transcript["segments"]
            if chunk.start_s <= s["start"] < chunk.end_s
        ]
        assert inside != []
        assert all(chunk.start_s <= s["end"] <= chunk.end_s + 1e-6 for s in inside)
    assert transcript["full_text"] == " ".join(
        s["text"] for s in transcript["segments"]
    )


REPEATED_CLIP = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "system"
    / "resources"
    / "videos"
    / "v_-D1gdv_gQyw.mp4"
)
REPEATS = 36


@pytest.fixture(scope="module")
def repeated_speech_wav(tmp_path_factory):
    """The first ten seconds of a clip's speech, played back to back."""
    samples = pcm16_wav_samples(AudioProcessor._extract_audio_wav(REPEATED_CLIP))
    path = tmp_path_factory.mktemp("repeated") / "ten_seconds_repeated.wav"
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        for _ in range(REPEATS):
            out.writeframes(samples[:160_000].tobytes())
    return path


def test_speech_that_repeats_is_transcribed_on_the_cluster(
    vllm_asr_url, voice_url, repeated_speech_wav, tmp_path, caplog
):
    """Each chunk holds the same ten seconds three times, so a faithful answer
    compresses like a decode loop. Whatever the server answers this run, the
    transcription succeeds, and a chunk whose json answer at 0.0 looped is
    decided at the loop-breaking temperatures: the first answer there that
    agrees with it keeps it as repeated speech, and json is asked no further."""
    chunks = split_for_whisper(pcm16_wav_samples(repeated_speech_wav.read_bytes()))
    assert len(chunks) == 13

    with (
        _Server(chunks, upstream=vllm_asr_url) as server,
        caplog.at_level(logging.WARNING, logger="test"),
    ):
        transcript = _processor(server.url, voice_url).transcribe_audio(
            repeated_speech_wav, tmp_path
        )

    assert "error" not in transcript, transcript.get("error")
    expected: set[str] = set()
    for chunk in chunks:
        inside = [
            s
            for s in transcript["segments"]
            if chunk.start_s <= s["start"] < chunk.end_s
        ]
        assert inside != [], chunk.index
        asked = [t for fmt, t in server.of_chunk(chunk.index) if fmt == J]
        answers = {
            t: answer["text"]
            for t, answer in zip(asked, server.answers_of(chunk.index, J), strict=True)
        }
        if 0.0 not in answers or compression_ratio(answers[0.0]) <= 2.4:
            continue
        agreeing = [
            (t, word_agreement(answers[0.0], answers[t]))
            for t in asked
            if t >= LOOP_BREAKING_TEMPERATURE
            and word_agreement(answers[0.0], answers[t]) >= REPEATED_SPEECH_AGREEMENT
        ]
        if agreeing:
            temperature, agreement = agreeing[0]
            assert asked == [t for t in FALLBACK_TEMPERATURES if t <= temperature]
            expected.add(
                f"{repeated_speech_wav}: chunk {chunk.index} "
                f"({chunk.start_s:.2f}-{chunk.end_s:.2f}s) looped at temperature "
                f"0.0 and its answer at temperature {temperature:.1f} agrees with "
                f"it ({agreement:.2f}): kept as repeated speech"
            )
    kept = {
        record.getMessage()
        for record in caplog.records
        if record.getMessage().endswith("kept as repeated speech")
    }
    assert expected != set()
    assert kept == expected


def test_an_empty_timed_answer_is_asked_again_at_the_next_temperature(
    vllm_asr_url, voice_url, speech_chunks, tmp_path
):
    first_timed = []

    def blank_chunk_1s_first_timed(chunk, fields):
        if (chunk, fields["response_format"]) == (1, V) and not first_timed:
            first_timed.append(fields["temperature"])
            return ""
        return None

    with _Server(
        speech_chunks, upstream=vllm_asr_url, rewrite=blank_chunk_1s_first_timed
    ) as server:
        transcript = _processor(server.url, voice_url).transcribe_audio(
            SPEECH_CLIP, tmp_path
        )

    assert "error" not in transcript, transcript.get("error")
    assert first_timed == ["0.0"]
    assert server.of_chunk(1)[:3] == [(V, 0.0), (J, 0.0), (V, 0.2)]


def test_a_chunk_never_timed_keeps_its_untimed_text_as_one_segment(
    vllm_asr_url, voice_url, speech_chunks, tmp_path, caplog
):
    """Chunk 1's timed answers come back empty, so its json answer spans it.
    Which json answer that is follows from what the server answered: the one
    at 0.0 when it did not loop; otherwise the one the comparison at the
    loop-breaking temperatures names."""
    chunk = speech_chunks[1]

    with (
        _Server(
            speech_chunks,
            upstream=vllm_asr_url,
            rewrite=lambda index, fields: (
                "" if (index, fields["response_format"]) == (1, V) else None
            ),
        ) as server,
        caplog.at_level(logging.WARNING, logger="test"),
    ):
        transcript = _processor(server.url, voice_url).transcribe_audio(
            SPEECH_CLIP, tmp_path
        )

    assert "error" not in transcript, transcript.get("error")
    asked = [t for fmt, t in server.of_chunk(1) if fmt == J]
    texts = dict(zip(asked, (a["text"] for a in server.answers_of(1, J)), strict=True))
    decisions = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith(f"{SPEECH_CLIP}: chunk 1 (")
        and (
            "kept as repeated speech" in record.getMessage()
            or "no answer repeats it" in record.getMessage()
            or "other answers agree with" in record.getMessage()
        )
    ]
    if compression_ratio(texts[0.0]) <= 2.4:
        assert (asked, decisions) == ([0.0], [])
        kept = texts[0.0]
    elif decisions and decisions[0].endswith("kept as repeated speech"):
        [decision] = decisions
        temperature = float(
            re.search(r"answer at temperature (\d\.\d) agrees", decision).group(1)
        )
        assert temperature >= LOOP_BREAKING_TEMPERATURE
        assert asked == [t for t in FALLBACK_TEMPERATURES if t <= temperature]
        kept = texts[0.0]
    else:
        assert asked == list(FALLBACK_TEMPERATURES)
        named = re.findall(
            r"kept the answer at temperature (\d\.\d)", "".join(decisions)
        )
        temperature = (
            float(named[0])
            if named
            else min(t for t in asked[1:] if compression_ratio(texts[t]) <= 2.4)
        )
        kept = texts[temperature]
    assert server.of_chunk(1) == [
        (fmt, t)
        for i, t in enumerate(FALLBACK_TEMPERATURES)
        for fmt in (V, J)
        if fmt == V or i < len(asked)
    ]
    assert [
        segment
        for segment in transcript["segments"]
        if chunk.start_s <= segment["start"] < chunk.end_s
    ] == [
        {
            "start": chunk.start_s,
            "end": chunk.start_s + len(chunk.samples) / 16000,
            "text": " ".join(kept.split()),
        }
    ]


def test_an_untimed_answer_looping_on_every_attempt_is_left_out_of_the_transcript(
    vllm_asr_url, voice_url, speech_chunks, tmp_path
):
    chunk = speech_chunks[1]

    def blank_and_loop_chunk_1(index, fields):
        if index != 1:
            return None
        return (
            ""
            if fields["response_format"] == V
            else LOOPS[float(fields["temperature"])]
        )

    with _Server(
        speech_chunks, upstream=vllm_asr_url, rewrite=blank_and_loop_chunk_1
    ) as server:
        transcript = _processor(server.url, voice_url).transcribe_audio(
            SPEECH_CLIP, tmp_path
        )

    dropped = [
        {
            "chunk_index": 1,
            "start_s": chunk.start_s,
            "end_s": chunk.end_s,
            "heard": "speech",
            "reason": "garbled",
            "compression_ratios": [compression_ratio(loop) for loop in LOOPS.values()],
        }
    ]
    owners = {
        next(
            candidate.index
            for candidate in speech_chunks
            if candidate.start_s <= segment["start"] < candidate.end_s
        )
        for segment in transcript["segments"]
    }
    assert "error" not in transcript
    assert transcript["dropped_chunks"] == dropped
    assert owners == {c.index for c in speech_chunks} - {1}
    assert server.of_chunk(1) == [
        (fmt, t) for t in FALLBACK_TEMPERATURES for fmt in (V, J)
    ]
    written = json.loads(
        (tmp_path / "transcripts" / f"{SPEECH_CLIP.stem}_transcript.json").read_text()
    )
    assert written["dropped_chunks"] == dropped


def test_a_server_answering_empty_for_speech_fails_the_transcription(
    vllm_asr_url, voice_url, speech_chunks, tmp_path
):
    with _Server(
        speech_chunks, upstream=vllm_asr_url, rewrite=lambda index, fields: ""
    ) as server:
        with pytest.raises(ContentProcessingError) as raised:
            _processor(server.url, voice_url).transcribe_audio(SPEECH_CLIP, tmp_path)

    assert raised.value.context == {
        "original_type": "EmptyTranscriptError",
        "content_path": str(SPEECH_CLIP),
        "stage": "transcription",
        "profile": None,
    }
    assert type(raised.value.__cause__) is EmptyTranscriptError
    assert raised.value.args[0].startswith(f"{SPEECH_CLIP}: chunk 0 (0.00-")
    assert raised.value.args[0].endswith(
        "carries sound but came back with an empty transcript on all "
        f"{TRANSCRIBE_ATTEMPTS} attempts"
    )
    assert list((tmp_path / "transcripts").iterdir()) == []
    assert server.of_chunk(0) == [
        (fmt, t) for t in FALLBACK_TEMPERATURES for fmt in (V, J)
    ]
