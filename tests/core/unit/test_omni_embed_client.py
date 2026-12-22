"""The EmbeddingGemma 2 client: the exact message it posts to the vLLM pooling
server, the vector it returns, and how it fails.

A test-owned HTTP server stands in for ``vllm_omni_embed``, records every
request body, and answers from a per-test script.
"""

from __future__ import annotations

import base64
import io
import json
import socket
import subprocess
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from cogniverse_core.common.models.model_loaders import (
    OMNI_QUERY_PROMPT,
    ModelLoaderFactory,
    NoAudioStreamError,
    RemoteInferenceClient,
    _extract_audio_wav_b64,
    _extract_segment_b64,
    audio_windows,
    get_or_load_model,
)
from cogniverse_core.ingestion.exceptions import is_transient_failure
from cogniverse_foundation.config.inference_service import (
    InferenceServiceUnavailableError,
)

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

CORPUS_VIDEO = Path("tests/system/resources/videos/v_-6dz6tBH77I.mp4")


class _OmniServer:
    """Answers ``POST /v1/embeddings`` with ``answer(body) -> (status, payload)``."""

    def __init__(self, answer) -> None:
        self.bodies: list[dict] = []
        self._lock = threading.Lock()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                length = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(length))
                with owner._lock:
                    owner.bodies.append(body)
                status, payload = answer(body)
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "_OmniServer":
        self.thread.start()
        return self

    def __exit__(self, *args) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def _vector(*leading: float) -> list[float]:
    return list(leading) + [0.0] * (768 - len(leading))


def _ok(vector: list[float]):
    return 200, {"data": [{"index": 0, "embedding": vector}]}


def _loader(url: str, modalities: list[str]):
    loader = ModelLoaderFactory.create_loader(
        "google/embeddinggemma-2",
        {
            "model_loader": "embeddinggemma2",
            "remote_inference_url": url,
            "modalities": modalities,
        },
    )
    wrapper, _ = loader.load_model()
    return wrapper


def _tone_video(path: Path, seconds: float) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={seconds}:size=64x64:rate=10",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={seconds}",
            "-shortest",
            "-y",
            str(path),
        ],
        capture_output=True,
        check=True,
    )
    return path


def _silent_track_video(path: Path, seconds: float) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={seconds}:size=64x64:rate=10",
            "-y",
            str(path),
        ],
        capture_output=True,
        check=True,
    )
    return path


def _numbered_video(path: Path, seconds: float, *extra: str) -> Path:
    """10 fps, with a tone; frame ``n`` is flat grey at luma ``16 + 2 * (n % 100)``."""
    subprocess.run(
        [
            "ffmpeg",
            "-f",
            "lavfi",
            "-i",
            f"color=black:size=64x64:rate=10:duration={seconds},"
            "geq=lum='16+2*mod(N,100)':cb=128:cr=128",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={seconds}",
            "-shortest",
            *extra,
            "-y",
            str(path),
        ],
        capture_output=True,
        check=True,
    )
    return path


def _luma_frames(source: Path, width: int, height: int) -> np.ndarray:
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(source),
            "-vf",
            f"scale={width}:{height},format=yuv420p,extractplanes=y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width)


def _cut(source: Path, start: float, end: float, into: Path) -> Path:
    into.write_bytes(base64.b64decode(_extract_segment_b64(source, start, end)))
    return into


def _stream_types(media: Path) -> list[str]:
    return subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "csv=p=0",
            str(media),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()


def _wav_samples(b64: str) -> tuple[int, int, int]:
    with wave.open(io.BytesIO(base64.b64decode(b64))) as wav:
        return wav.getframerate(), wav.getnchannels(), wav.getnframes()


def test_document_request_is_the_exact_message(tmp_path):
    video = _tone_video(tmp_path / "tone.mp4", 2.0)
    with _OmniServer(lambda body: _ok(_vector(1.0))) as server:
        _loader(server.url, ["video", "audio"]).process_video_segment(video, 0.0, 2.0)

    [body] = server.bodies
    assert set(body) == {"model", "messages", "add_special_tokens"}
    assert (body["model"], body["add_special_tokens"]) == (
        "google/embeddinggemma-2",
        True,
    )
    [message] = body["messages"]
    assert set(message) == {"role", "content"}
    assert message["role"] == "user"
    content = message["content"]
    # Media carries no task prefix: EmbeddingGemma 2 prefixes text only.
    assert [sorted(part) for part in content] == [
        ["type", "video_url"],
        ["input_audio", "type"],
    ]
    assert [part["type"] for part in content] == ["video_url", "input_audio"]
    assert content[0]["video_url"]["url"].startswith("data:video/mp4;base64,")
    assert content[1]["input_audio"]["format"] == "wav"
    assert _wav_samples(content[1]["input_audio"]["data"]) == (16000, 1, 32000)


@pytest.mark.parametrize(
    ("name", "encoder"),
    (
        ("numbered.mp4", ()),
        ("numbered.mkv", ("-c:v", "libvpx-vp9", "-c:a", "libopus")),
    ),
    ids=("mp4", "mkv"),
)
def test_segment_cut_is_one_frame_per_second_from_its_start(tmp_path, name, encoder):
    source = _numbered_video(tmp_path / name, 12.0, *encoder)

    cut = _cut(source, 2.0, 9.0, tmp_path / "cut.mp4")

    # The embedder samples one frame per second, so the cut holds exactly
    # those: source frames 20, 30, ... 80 of the 10 fps file, and no audio.
    luma = _luma_frames(cut, 64, 64).reshape(-1, 64 * 64).mean(axis=1)
    assert [round((float(value) - 16) / 2) for value in luma] == [
        20,
        30,
        40,
        50,
        60,
        70,
        80,
    ]
    assert _stream_types(cut) == ["video"]


def test_segment_cut_of_a_camera_video_keeps_the_frame_at_each_second(tmp_path):
    cut = _cut(CORPUS_VIDEO, 1.0, 7.0, tmp_path / "cut.mp4")

    source = _luma_frames(CORPUS_VIDEO, 160, 120).astype(np.int16)
    sent = _luma_frames(cut, 160, 120).astype(np.int16)
    nearest = [int(np.abs(source - frame).mean(axis=(1, 2)).argmin()) for frame in sent]
    # 29.97 fps: the frame shown at 1 s, 2 s, ... 6 s.
    assert nearest == [30, 60, 90, 120, 150, 180]
    assert _stream_types(cut) == ["video"]


def test_segment_cut_time_does_not_grow_with_its_offset(tmp_path):
    source = tmp_path / "long.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=duration=230:size=640x360:rate=30",
            "-g",
            "30",
            "-preset",
            "ultrafast",
            "-y",
            str(source),
        ],
        capture_output=True,
        check=True,
    )

    def seconds(start: float) -> float:
        timings = []
        for _ in range(3):
            began = time.monotonic()
            _extract_segment_b64(source, start, start + 5.0)
            timings.append(time.monotonic() - began)
        return min(timings)

    at_start, deep = seconds(0.0), seconds(200.0)

    # Decoding the 200 s before the cut would cost several times the cut.
    assert deep <= 1.5 * at_start, (at_start, deep)


def test_audio_window_request_is_the_bare_audio(tmp_path):
    video = _tone_video(tmp_path / "tone.mp4", 2.0)
    with _OmniServer(lambda body: _ok(_vector(1.0))) as server:
        _loader(server.url, ["audio"]).embed_audio_window(video, 0.5, 1.5)

    [body] = server.bodies
    assert body["messages"] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_audio",
                    "input_audio": {
                        "data": _extract_audio_wav_b64(video, 0.5, 1.5),
                        "format": "wav",
                    },
                }
            ],
        }
    ]


def test_a_frames_only_profile_sends_no_audio(tmp_path):
    video = _tone_video(tmp_path / "tone.mp4", 2.0)
    with _OmniServer(lambda body: _ok(_vector(1.0))) as server:
        _loader(server.url, ["video"]).process_video_segment(video, 0.0, 2.0)

    [body] = server.bodies
    assert [part["type"] for part in body["messages"][0]["content"]] == [
        "video_url",
    ]


def test_a_chunk_of_a_video_without_audio_is_its_frames_alone(tmp_path):
    video = _silent_track_video(tmp_path / "no_audio.mp4", 2.0)
    with _OmniServer(lambda body: _ok(_vector(3.0, 4.0))) as server:
        chunk = _loader(server.url, ["video", "audio"]).process_video_segment(
            video, 0.0, 2.0
        )
        _loader(server.url, ["video"]).process_video_segment(video, 0.0, 2.0)

    with_audio_profile, frames_only_profile = server.bodies
    assert with_audio_profile["messages"] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "video_url",
                    "video_url": {
                        "url": "data:video/mp4;base64,"
                        + _extract_segment_b64(video, 0.0, 2.0)
                    },
                }
            ],
        }
    ]
    assert with_audio_profile == frames_only_profile
    np.testing.assert_allclose(
        chunk["embeddings_np"], _vector(0.6, 0.8), rtol=0, atol=1e-7
    )


@pytest.mark.parametrize(
    "embed",
    (
        lambda wrapper, video: wrapper.process_video_segment(video, 0.0, 1.0),
        lambda wrapper, video: wrapper.embed_audio_window(video, 0.0, 1.0),
        lambda wrapper, video: wrapper.embed_audio_clip(video),
    ),
    ids=("segment", "window", "clip"),
)
def test_an_audio_profile_refuses_media_without_audio(tmp_path, embed):
    video = _silent_track_video(tmp_path / "no_audio.mp4", 1.0)
    with _OmniServer(lambda body: _ok(_vector(1.0))) as server:
        with pytest.raises(NoAudioStreamError) as caught:
            embed(_loader(server.url, ["audio"]), video)

    assert str(caught.value) == f"{video} has no audio stream to embed"
    assert server.bodies == []


def test_a_failed_audio_probe_is_not_read_as_a_silent_video(tmp_path, monkeypatch):
    video = _tone_video(tmp_path / "tone.mp4", 1.0)
    run = subprocess.run

    def probe_dies(args, **kwargs):
        if args[0] == "ffprobe":
            raise subprocess.CalledProcessError(1, args, stderr="moov atom not found")
        return run(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", probe_dies)
    with _OmniServer(lambda body: _ok(_vector(1.0))) as server:
        with pytest.raises(subprocess.CalledProcessError) as caught:
            _loader(server.url, ["video", "audio"]).process_video_segment(
                video, 0.0, 1.0
            )

    assert caught.value.stderr == "moov atom not found"
    assert server.bodies == []


def test_a_silent_chunk_on_a_failing_service_raises_after_one_attempt(tmp_path):
    video = _silent_track_video(tmp_path / "no_audio.mp4", 1.0)
    with _OmniServer(lambda body: (503, {"error": "engine loading"})) as server:
        with pytest.raises(InferenceServiceUnavailableError) as caught:
            _loader(server.url, ["video", "audio"]).process_video_segment(
                video, 0.0, 1.0
            )

    assert str(caught.value) == (
        f'vllm_omni_embed at {server.url} failed (503): {{"error": "engine loading"}}'
    )
    assert is_transient_failure(caught.value) is True
    assert [
        [part["type"] for part in body["messages"][0]["content"]]
        for body in server.bodies
    ] == [["video_url"]]


def test_concurrent_silent_and_sounding_chunks_each_send_their_own_parts(tmp_path):
    silent = _silent_track_video(tmp_path / "no_audio.mp4", 1.0)
    sounding = _tone_video(tmp_path / "tone.mp4", 1.0)
    in_flight = threading.Barrier(8, timeout=60)

    def answer(body):
        in_flight.wait()
        parts = [part["type"] for part in body["messages"][0]["content"]]
        return _ok(
            {
                ("video_url",): _vector(1.0),
                ("video_url", "input_audio"): _vector(0.0, 1.0),
            }[tuple(parts)]
        )

    with _OmniServer(answer) as server:
        wrapper = _loader(server.url, ["video", "audio"])
        with ThreadPoolExecutor(max_workers=8) as pool:
            vectors = list(
                pool.map(
                    lambda video: wrapper.process_video_segment(video, 0.0, 1.0)[
                        "embeddings_np"
                    ],
                    [silent, sounding] * 4,
                )
            )

    assert [int(np.argmax(vector)) for vector in vectors] == [0, 1] * 4
    assert len(server.bodies) == 8


def test_cached_profiles_on_one_service_send_their_own_modalities(tmp_path):
    # The audio profile and the video+audio profile share the model and the
    # service URL; whichever loads first must not decide what the other sends.
    video = _tone_video(tmp_path / "tone.mp4", 2.0)

    def load(modalities: list[str]):
        return get_or_load_model(
            "google/embeddinggemma-2",
            {
                "model_loader": "embeddinggemma2",
                "remote_inference_url": server.url,
                "modalities": modalities,
            },
        )[0]

    with _OmniServer(lambda body: _ok(_vector(1.0))) as server:
        audio_only = load(["audio"])
        video_and_audio = load(["video", "audio"])
        video_and_audio.process_video_segment(video, 0.0, 2.0)
        audio_only.process_video_segment(video, 0.0, 2.0)
        reordered = load(["audio", "video"])

    assert [
        [part["type"] for part in body["messages"][0]["content"]]
        for body in server.bodies
    ] == [["video_url", "input_audio"], ["input_audio"]]
    assert (audio_only.modalities, video_and_audio.modalities) == (
        ("audio",),
        ("video", "audio"),
    )
    assert reordered is video_and_audio


def test_query_text_carries_the_query_prompt():
    with _OmniServer(lambda body: _ok(_vector(1.0))) as server:
        _loader(server.url, ["video", "audio"]).embed_text("a dog barks")

    [body] = server.bodies
    assert body["messages"][0]["content"] == [
        {"type": "text", "text": "task: search result | query: a dog barks"}
    ]
    assert OMNI_QUERY_PROMPT == "task: search result | query: "


def test_vector_is_l2_normalized():
    with _OmniServer(lambda body: _ok(_vector(3.0, 4.0))) as server:
        vector = _loader(server.url, ["audio"]).embed_text("cat")

    assert vector.dtype == np.float32
    assert vector.shape == (768,)
    np.testing.assert_allclose(vector[:3], [0.6, 0.8, 0.0], atol=1e-7)
    assert float(np.linalg.norm(vector)) == pytest.approx(1.0, abs=1e-6)


def test_wrong_width_raises():
    with _OmniServer(lambda body: _ok([1.0] * 767)) as server:
        with pytest.raises(ValueError) as caught:
            _loader(server.url, ["audio"]).embed_text("cat")

    assert str(caught.value) == (
        f"vllm_omni_embed at {server.url} returned a 767-dim vector; "
        "the service contract is 768"
    )


def test_audio_windows_golden():
    assert audio_windows(25.0) == [(0.0, 10.0), (10.0, 20.0), (20.0, 25.0)]
    assert audio_windows(0.4) == [(0.0, 0.4)]
    assert audio_windows(10.0) == [(0.0, 10.0)]
    assert audio_windows(18.065125) == [(0.0, 10.0), (10.0, 18.065125)]


def test_audio_window_of_a_chunk_past_the_end_stops_at_the_end():
    rate, channels, samples = _wav_samples(
        _extract_audio_wav_b64(CORPUS_VIDEO, 5.0, 11.0)
    )

    assert (rate, channels) == (16000, 1)
    assert abs(samples - round((8.057324 - 5.0) * 16000)) <= 160


def test_audio_window_of_a_video_without_an_audio_stream_raises(tmp_path):
    video = _silent_track_video(tmp_path / "no_audio.mp4", 1.0)

    with pytest.raises(ValueError) as caught:
        _extract_audio_wav_b64(video, 0.0, 1.0)

    assert str(caught.value) == f"{video} has no audio stream to embed"


def test_concurrent_embeds_land_on_their_own_text():
    def answer(body):
        text = body["messages"][0]["content"][0]["text"]
        index = int(text.rsplit(" ", 1)[1])
        return _ok(_vector(*([0.0] * index), 1.0))

    with _OmniServer(answer) as server:
        wrapper = _loader(server.url, ["audio"])
        barrier = threading.Barrier(8)
        results: dict[int, np.ndarray] = {}

        def embed(index: int) -> None:
            barrier.wait()
            results[index] = wrapper.embed_text(f"item {index}")

        threads = [threading.Thread(target=embed, args=(i,)) for i in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)

    assert sorted(results) == list(range(8))
    assert {index: int(np.argmax(vector)) for index, vector in results.items()} == {
        index: index for index in range(8)
    }
    assert len(server.bodies) == 8


def _dead_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_down_service_raises_naming_the_service():
    url = f"http://127.0.0.1:{_dead_port()}"
    client = RemoteInferenceClient(url)

    with pytest.raises(InferenceServiceUnavailableError) as caught:
        client.embed_messages([{"type": "text", "text": "x"}], timeout=2.0)

    assert caught.value.service == "vllm_omni_embed"
    assert str(caught.value).startswith(f"vllm_omni_embed at {url} did not answer: ")


def test_a_5xx_raises_with_the_server_body():
    def answer(body):
        return 500, {"error": "engine dead"}

    with _OmniServer(answer) as server:
        client = RemoteInferenceClient(server.url)
        with pytest.raises(InferenceServiceUnavailableError) as caught:
            client.embed_messages([{"type": "text", "text": "x"}], timeout=2.0)

    assert caught.value.service == "vllm_omni_embed"
    assert str(caught.value) == (
        f'vllm_omni_embed at {server.url} failed (500): {{"error": "engine dead"}}'
    )
    assert len(server.bodies) == 3


def test_a_400_is_not_retried_and_carries_the_server_body():
    def answer(body):
        return 400, {"error": "prompt exceeds 8192 tokens"}

    with _OmniServer(answer) as server:
        client = RemoteInferenceClient(server.url)
        with pytest.raises(ValueError) as caught:
            client.embed_messages([{"type": "text", "text": "x"}], timeout=2.0)

    assert str(caught.value) == (
        f"vllm_omni_embed at {server.url} rejected the request (400): "
        '{"error": "prompt exceeds 8192 tokens"}'
    )
    assert len(server.bodies) == 1


def test_a_hung_service_times_out_within_the_retry_budget():
    def answer(body):
        time.sleep(3.0)
        return _ok(_vector(1.0))

    with _OmniServer(answer) as server:
        client = RemoteInferenceClient(server.url)
        started = time.monotonic()
        with pytest.raises(InferenceServiceUnavailableError) as caught:
            client.embed_messages([{"type": "text", "text": "x"}], timeout=0.5)
        elapsed = time.monotonic() - started

    assert caught.value.service == "vllm_omni_embed"
    # Three 0.5 s attempts plus at most 0.5 s and 1.0 s of backoff (+ jitter).
    assert elapsed < 4.5
    assert len(server.bodies) == 3


def test_a_query_on_a_failing_service_is_attempted_once():
    with _OmniServer(lambda body: (500, {"error": "engine dead"})) as server:
        with pytest.raises(InferenceServiceUnavailableError) as caught:
            _loader(server.url, ["video", "audio"]).embed_text("a dog barks")

    assert str(caught.value) == (
        f'vllm_omni_embed at {server.url} failed (500): {{"error": "engine dead"}}'
    )
    assert len(server.bodies) == 1


def test_a_query_on_a_hung_service_times_out_after_one_attempt():
    def answer(body):
        time.sleep(3.0)
        return _ok(_vector(1.0))

    with _OmniServer(answer) as server:
        loader = _loader(server.url, ["video", "audio"])
        loader.client.query_encode_timeout_s = 0.5
        started = time.monotonic()
        with pytest.raises(InferenceServiceUnavailableError) as caught:
            loader.embed_text("a dog barks")
        elapsed = time.monotonic() - started

    assert caught.value.service == "vllm_omni_embed"
    # One 0.5 s attempt; a retry would add at least another 0.5 s of backoff.
    assert elapsed < 1.0
    assert len(server.bodies) == 1


def test_unknown_modalities_are_refused_at_load():
    with pytest.raises(ValueError) as caught:
        _loader("http://127.0.0.1:1", ["video", "smell"])

    assert str(caught.value) == (
        "embeddinggemma2 modalities must be a non-empty subset of "
        "['audio', 'image', 'text', 'video'], got ['video', 'smell']"
    )


def _rows(body: dict) -> tuple[int, dict]:
    """One vector per text, ``(3, 4 * position)`` before normalization, rows out
    of order as a batching server may return them."""
    rows = [
        {"index": i, "embedding": _vector(3.0, 4.0 * (i % 2))}
        for i, _ in enumerate(body["input"])
    ]
    return 200, {"data": rows[::-1]}


def test_document_text_is_sent_behind_its_titles_sixteen_a_request():
    texts = [f"window {n}" for n in range(18)]
    titles = [f"report.md > Part {n}\n" for n in range(17)] + [None]
    with _OmniServer(_rows) as server:
        vectors = _loader(server.url, ["text"]).encode(texts, titles=titles)

    prompted = [
        f"title: report.md > Part {n} | text: window {n}" for n in range(17)
    ] + ["title: none | text: window 17"]
    assert sorted(server.bodies, key=lambda body: body["input"]) == [
        {"model": "google/embeddinggemma-2", "input": prompted[:16]},
        {"model": "google/embeddinggemma-2", "input": prompted[16:]},
    ]
    assert (vectors.shape, vectors.dtype) == ((18, 768), np.float32)
    np.testing.assert_allclose(vectors[:, :2], [[1.0, 0.0], [0.6, 0.8]] * 9, atol=1e-6)


def test_text_queries_carry_the_query_prompt_and_are_tried_once():
    with _OmniServer(lambda body: (503, {"error": "busy"})) as server:
        with pytest.raises(InferenceServiceUnavailableError):
            _loader(server.url, ["text"]).encode(["a dog barks"], is_query=True)

    assert server.bodies == [
        {
            "model": "google/embeddinggemma-2",
            "input": ["task: search result | query: a dog barks"],
        }
    ]


def test_document_text_is_retried_past_a_busy_server():
    answers = iter([(503, {"error": "busy"}), (503, {"error": "busy"})])
    with _OmniServer(lambda body: next(answers, None) or _rows(body)) as server:
        vectors = _loader(server.url, ["text"]).encode(["one"])

    assert [body["input"] for body in server.bodies] == [
        ["title: none | text: one"]
    ] * 3
    np.testing.assert_allclose(vectors[0, :2], [1.0, 0.0], atol=1e-6)


def test_text_windows_tile_the_text_at_whole_words():
    text = "word " * 600

    [spans] = _loader("http://omni.test:8000", ["text"]).text_windows([text])

    assert spans == [(0, 1300), (1300, 2600), (2600, 3000)]


def test_encoding_no_text_or_unmatched_titles_raises_before_a_request():
    with _OmniServer(_rows) as server:
        loader = _loader(server.url, ["text"])
        with pytest.raises(ValueError, match="needs at least one text"):
            loader.encode([])
        with pytest.raises(ValueError):
            loader.encode(["one", "two"], titles=["only one"])

    assert server.bodies == []
