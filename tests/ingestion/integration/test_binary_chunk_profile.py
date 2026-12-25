"""The 30-second EmbeddingGemma 2 video profile, stored as sign bits alone.

The production pipeline cuts synthetic videos into chunks, embeds each through
a test-owned EmbeddingGemma 2 endpoint (OpenAI-compatible ``/v1/embeddings``)
and feeds the session's Vespa; the search route ranks them. The endpoint
decodes every clip it is sent, so it knows which chunk of which video it is
and how many frames it holds: a video's frames carry the second they belong
to in their luma and the video's number in their chroma.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import socket
import subprocess
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import requests
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cogniverse_core.common.models.model_loaders import OMNI_QUERY_PROMPT
from cogniverse_core.common.models.whisper_transcription import (
    WHISPER_SAMPLE_RATE,
    pcm16_wav_samples,
)
from cogniverse_core.query.encoders import QueryEncoderFactory
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.inference_specs import get_inference_service_spec
from cogniverse_runtime.agent_dispatcher import found_items
from cogniverse_runtime.http_errors import (
    QUERY_ENCODER_RETRY_AFTER_S,
    QUERY_ENCODER_UNAVAILABLE,
)
from cogniverse_runtime.ingestion.pipeline import PipelineConfig, VideoIngestionPipeline
from cogniverse_runtime.ingestion.processors.chunk_description_processor import (
    CHUNK_DESCRIPTION_MAX_TOKENS,
    CHUNK_DESCRIPTION_PROMPT,
    ChunkDescriptionError,
    ChunkDescriptionProcessor,
)
from cogniverse_runtime.ingestion.processors.embedding_generator import (
    embedding_generator_impl,
)
from cogniverse_runtime.routers import search as search_router
from tests.ingestion.integration.conftest import telemetry_without_export
from tests.utils.vespa_test_helpers import (
    deploy_tenant_schema,
    make_config_manager,
    schema_full_name,
)
from tests.utils.voice_detection_http import ScriptedVoiceDetector

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

PROFILE = "video_embeddinggemma2_sv_chunk_30s"
REPO = Path(__file__).resolve().parents[3]
SCHEMAS_DIR = REPO / "configs" / "schemas"
DIM = get_inference_service_spec("vllm_omni_embed").output_dimension
SIDE = 64
FRAME_BYTES = SIDE * SIDE * 3 // 2

# name -> (number, seconds); the chunks each is cut into.
# island ends 1.5 s past its first chunk; a remainder under 2 s joins it.
VIDEOS = {
    "harbour": (0, 95),
    "market": (1, 40),
    "tunnel": (2, 31),
    "island": (3, 30.5),
    "lecture": (4, 40),
    "pier": (5, 40),
}
# pier is a Matroska file whose sound runs on after its last frame, which
# ends at second 36; OpenCV counts its frames over the sound's 40 seconds.
PICTURE_ENDS = {"pier": 36}
CONTAINERS = {"pier": ".mkv"}
CHUNKS = {
    "harbour": [(0.0, 30.0), (29.0, 59.0), (58.0, 88.0), (87.0, 95.0)],
    "market": [(0.0, 30.0), (29.0, 40.0)],
    "tunnel": [(0.0, 30.0), (29.0, 31.0)],
    "island": [(0.0, 30.5)],
    "lecture": [(0.0, 30.0), (29.0, 40.0)],
    "pier": [(0.0, 30.0), (29.0, 40.0)],
}
# lecture's sound: a tone per spoken word over the seconds it is spoken in,
# silence between; no word is spoken across second 29-30, where speech-to-text
# cuts the audio.
SPOKEN = {"alpha": (400, 2, 12), "bravo": (800, 15, 27), "charlie": (1200, 32, 38)}
# The query is positive in every dimension, so a chunk's Hamming distance from
# it is the number of dimensions the chunk negates, and the float query over
# the stored bits costs it twice the query's weight in each of them.
QUERY = "a ferry docking at the pier"
QUERY_WEIGHTS = {0: 5.0, 4: 0.1, 5: 0.1, 6: 0.1}
NEGATED = {
    ("harbour", 0): [0],  # distance 1, costs 10
    ("harbour", 29): [1],  # distance 1, costs 2
    ("harbour", 58): list(range(10, 20)),
    ("harbour", 87): list(range(20, 50)),
    ("market", 0): [2, 3],  # distance 2, costs 4
    ("market", 29): [0, 1],
    ("tunnel", 0): [4, 5, 6],  # distance 3, costs 0.6
    ("tunnel", 29): list(range(100, 200)),
    ("island", 0): [],  # the query itself, in another tenant
    ("lecture", 0): list(range(200, 300)),
    ("lecture", 29): list(range(300, 400)),
    ("pier", 0): list(range(400, 450)),
    ("pier", 29): list(range(450, 500)),
}
NAME_OF = {number: name for name, (number, _) in VIDEOS.items()}


def _query_vector() -> np.ndarray:
    vector = np.ones(DIM, dtype=np.float64)
    for dim, weight in QUERY_WEIGHTS.items():
        vector[dim] = weight
    return vector / np.linalg.norm(vector)


def _chunk_vector(name: str, start: int) -> np.ndarray:
    vector = np.ones(DIM, dtype=np.float64)
    vector[NEGATED[(name, start)]] = -1.0
    return vector / np.linalg.norm(vector)


def _sign_bits(vector: np.ndarray) -> list[int]:
    return np.packbits(vector > 0).astype(np.int8).tolist()


def _sound(name: str, seconds: float) -> str:
    if name != "lecture":
        return f"sine=frequency=440:duration={seconds}"
    tones = "+".join(
        f"0.5*sin(2*PI*{hertz}*t)*between(t,{start},{end})"
        for hertz, start, end in SPOKEN.values()
    )
    return f"aevalsrc='{tones}':d={seconds}:s=16000"


def _make_video(folder: Path, name: str) -> Path:
    number, seconds = VIDEOS[name]
    path = folder / f"{name}{CONTAINERS.get(name, '.mp4')}"
    subprocess.run(
        [
            "ffmpeg",
            "-f",
            "lavfi",
            "-i",
            f"color=black:size={SIDE}x{SIDE}:rate=10:"
            f"duration={PICTURE_ENDS.get(name, seconds)},"
            f"geq=lum='16+2*mod(floor(N/10),100)':cb={100 + 20 * number}:cr=128",
            "-f",
            "lavfi",
            "-i",
            _sound(name, seconds),
            "-t",
            str(seconds),
            "-y",
            str(path),
        ],
        capture_output=True,
        check=True,
    )
    return path


def _decode_clip(b64: str) -> tuple[str, int, int]:
    """The video a posted clip was cut from, the second it starts at and the
    frames it holds."""
    with tempfile.TemporaryDirectory() as folder:
        clip = Path(folder) / "clip.mp4"
        clip.write_bytes(base64.b64decode(b64))
        raw = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(clip),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv420p",
                "-",
            ],
            capture_output=True,
            check=True,
        ).stdout
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, FRAME_BYTES)
    luma = float(frames[0, : SIDE * SIDE].mean())
    chroma = float(frames[0, SIDE * SIDE : SIDE * SIDE * 5 // 4].mean())
    return NAME_OF[round((chroma - 100) / 20)], round((luma - 16) / 2), len(frames)


class _Omni:
    """An EmbeddingGemma 2 endpoint answering each chunk and the query with
    its own vector. ``fail`` names chunks answered 503; ``gate``, when set,
    holds every chunk request until that many are waiting."""

    def __init__(self) -> None:
        self.clips: list[tuple[str, int, int, list[str]]] = []
        self.fail: set[tuple[str, int]] = set()
        self.gate: threading.Barrier | None = None
        self._lock = threading.Lock()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                content = body["messages"][0]["content"]
                status, payload = owner._answer(content)
                raw = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def _answer(self, content: list[dict]) -> tuple[int, dict]:
        types = [part["type"] for part in content]
        if types == ["text"]:
            text = content[0]["text"]
            if text != f"{OMNI_QUERY_PROMPT}{QUERY}":
                return 400, {"error": f"unexpected query text {text!r}"}
            return 200, {"data": [{"embedding": _query_vector().tolist()}]}
        name, start, frames = _decode_clip(
            content[0]["video_url"]["url"].split(",", 1)[1]
        )
        with self._lock:
            self.clips.append((name, start, frames, types))
        if self.gate is not None:
            self.gate.wait()
        if (name, start) in self.fail:
            return 503, {"error": "omni embed overloaded"}
        return 200, {"data": [{"embedding": _chunk_vector(name, start).tolist()}]}

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)


@contextmanager
def _omni():
    endpoint = _Omni()
    try:
        yield endpoint
    finally:
        endpoint.close()


@contextmanager
def _speech_to_text():
    """A speech-to-text endpoint naming each of lecture's tones as the word
    it stands for, timed within the audio it is sent."""
    window = WHISPER_SAMPLE_RATE // 2

    def heard(samples: np.ndarray) -> list[dict]:
        runs: list[dict] = []
        for index in range(len(samples) // window):
            piece = samples[index * window : (index + 1) * window].astype(np.float64)
            if np.sqrt(np.mean(piece**2)) < 1000:
                continue
            hertz = int(np.argmax(np.abs(np.fft.rfft(piece)))) * 2
            word = min(SPOKEN, key=lambda name: abs(SPOKEN[name][0] - hertz))
            if runs and runs[-1]["text"] == f" {word}" and runs[-1]["end"] == index / 2:
                runs[-1]["end"] = (index + 1) / 2
            else:
                runs.append(
                    {"start": index / 2, "end": (index + 1) / 2, "text": f" {word}"}
                )
        return runs

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            body = json.dumps(
                {"data": [{"id": get_inference_service_spec("vllm_asr").model_id}]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            sent = self.rfile.read(int(self.headers["Content-Length"]))
            samples = pcm16_wav_samples(
                sent[sent.index(b"RIFF") : sent.rindex(b"\r\n--")]
            )
            segments = heard(samples)
            answer: dict = {"text": "".join(s["text"] for s in segments)}
            if b'name="response_format"\r\n\r\nverbose_json\r\n' in sent:
                answer.update(
                    language="en",
                    duration=str(len(samples) / WHISPER_SAMPLE_RATE),
                    segments=segments,
                )
            body = json.dumps(answer).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


def _decode_frame(b64: str) -> tuple[str, int]:
    """The video a posted JPEG frame was taken from and the second it shows."""
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "image2pipe",
            "-c:v",
            "mjpeg",
            "-i",
            "-",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-",
        ],
        input=base64.b64decode(b64),
        capture_output=True,
        check=True,
    ).stdout
    frame = np.frombuffer(raw, dtype=np.uint8)
    assert len(frame) == FRAME_BYTES, len(frame)
    luma = float(frame[: SIDE * SIDE].mean())
    chroma = float(frame[SIDE * SIDE : SIDE * SIDE * 5 // 4].mean())
    return NAME_OF[round((chroma - 100) / 20)], round((luma - 16) / 2)


class _Describer:
    """A vision chat endpoint that names the frames it is sent: the video
    and the second each shows. ``fail`` names chunks, by video and first
    frame's second, answered 503; ``empty`` names chunks answered with no
    text; ``gate``, when set, holds every request until that many wait, and
    ``hold`` keeps each one that many seconds longer."""

    MODEL = get_inference_service_spec("vllm_llm_student").model_id

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.fail: set[tuple[str, int]] = set()
        self.empty: set[tuple[str, int]] = set()
        self.gate: threading.Barrier | None = None
        self.hold = 0.0
        self.in_flight = 0
        self.most_in_flight = 0
        self._lock = threading.Lock()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status: int, payload: dict) -> None:
                raw = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                self._send(200, {"data": [{"id": owner.MODEL}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self._send(*owner._answer(body))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def _answer(self, body: dict) -> tuple[int, dict]:
        content = body["messages"][0]["content"]
        frames = [
            _decode_frame(part["image_url"]["url"].split(",", 1)[1])
            for part in content[1:]
        ]
        name, seconds = frames[0][0], [second for _, second in frames]
        with self._lock:
            self.requests.append(
                {
                    "model": body["model"],
                    "max_tokens": body["max_tokens"],
                    "parts": [part["type"] for part in content],
                    "text": content[0]["text"],
                    "videos": sorted({video for video, _ in frames}),
                    "seconds": seconds,
                }
            )
            self.in_flight += 1
            self.most_in_flight = max(self.most_in_flight, self.in_flight)
        try:
            if self.gate is not None:
                self.gate.wait()
            threading.Event().wait(self.hold)
            if (name, seconds[0]) in self.fail:
                return 503, {"error": "describer overloaded"}
            written = (
                ""
                if (name, seconds[0]) in self.empty
                else f"  {name} frames\n" + " ".join(f"s{s}" for s in seconds) + " "
            )
            return 200, {"choices": [{"message": {"content": written}}]}
        finally:
            with self._lock:
                self.in_flight -= 1

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)


@contextmanager
def _describer():
    endpoint = _Describer()
    try:
        yield endpoint
    finally:
        endpoint.close()


def _described(name: str) -> dict[tuple[float, float], str]:
    """What ``_Describer`` writes for each chunk of a video: the seconds at
    the middle of the chunk's four quarters."""
    return {
        (start, end): f"{name} frames "
        + " ".join(
            f"s{int(start + (end - start) * (2 * quarter + 1) / 8)}"
            for quarter in range(4)
        )
        for start, end in CHUNKS[name]
    }


def _config_manager(
    shared_vespa,
    endpoint: str,
    speech_to_text: str = "http://127.0.0.1:9",
    voice_detector: str = "http://127.0.0.1:9",
    describer: str = "http://127.0.0.1:9",
):
    return make_config_manager(
        shared_vespa,
        inference_service_urls={
            "vllm_omni_embed": endpoint,
            "vllm_asr": speech_to_text,
            "clap_embed": voice_detector,
            "vllm_llm_student": describer,
        },
    )


def _shipped_profile() -> dict:
    shipped = json.loads((REPO / "configs" / "config.json").read_text())
    return shipped["backend"]["profiles"][PROFILE]


def _pipeline(
    shared_vespa,
    tenant: str,
    endpoint: str,
    config_manager=None,
    *,
    transcribe: bool | None = None,
    describe: bool = False,
) -> VideoIngestionPipeline:
    """The production pipeline for the shipped profile, its embedding service
    resolved to ``endpoint`` as the runtime resolves it. Given a
    ``config_manager`` it transcribes through that manager's speech-to-text,
    unless ``transcribe`` says otherwise; ``describe`` has it describe each
    chunk through the manager's vision chat service."""
    if transcribe is None:
        transcribe = config_manager is not None
    config_manager = config_manager or _config_manager(shared_vespa, endpoint)
    deploy_tenant_schema(
        shared_vespa,
        tenant_id=tenant,
        base_schema_name=PROFILE,
        config_manager=config_manager,
    )
    return VideoIngestionPipeline(
        tenant_id=tenant,
        schema_name=PROFILE,
        config=PipelineConfig(
            extract_keyframes=False,
            transcribe_audio=transcribe,
            generate_descriptions=describe,
            generate_embeddings=True,
        ),
        app_config={
            "backend": {
                "url": "http://localhost",
                "port": shared_vespa["http_port"],
                "config_port": shared_vespa["config_port"],
                "profiles": {PROFILE: _shipped_profile()},
            }
        },
        config_manager=config_manager,
        schema_loader=FilesystemSchemaLoader(SCHEMAS_DIR),
    )


def _stored(shared_vespa, tenant: str, name: str) -> dict[str, dict]:
    """Every document the tenant's schema holds for a video: id -> fields,
    read back from the document itself."""
    base = f"http://127.0.0.1:{shared_vespa['http_port']}"
    schema = schema_full_name(PROFILE, tenant)
    response = requests.post(
        f"{base}/search/",
        json={
            "yql": f'select * from {schema} where video_id contains "{name}"',
            "hits": 100,
        },
        timeout=30,
    )
    assert response.status_code == 200, response.text
    root = response.json()["root"]
    assert "errors" not in root, root
    stored = {}
    for hit in root.get("children", []):
        _, namespace, doctype, _, docid = hit["id"].split(":", 4)
        document = requests.get(
            f"{base}/document/v1/{namespace}/{doctype}/docid/{docid}",
            params={"format.tensors": "short-value"},
            timeout=30,
        )
        assert document.status_code == 200, document.text
        stored[docid] = document.json()["fields"]
    return stored


def _wait_for_count(shared_vespa, tenant: str, expected: int) -> None:
    base = f"http://127.0.0.1:{shared_vespa['http_port']}"
    schema = schema_full_name(PROFILE, tenant)
    count = None
    for _ in range(120):
        root = requests.post(
            f"{base}/search/",
            json={"yql": f"select * from {schema} where true", "hits": 0},
            timeout=30,
        ).json()["root"]
        count = root["fields"]["totalCount"]
        if count == expected:
            return
        threading.Event().wait(0.5)
    pytest.fail(f"{schema} holds {count} documents, expected {expected}")


@pytest.fixture(scope="module")
def videos(tmp_path_factory) -> dict[str, Path]:
    folder = tmp_path_factory.mktemp("binary_chunk_videos")
    return {name: _make_video(folder, name) for name in VIDEOS}


@pytest.fixture(scope="module")
def corpus(shared_vespa, videos):
    """Three videos ingested for one tenant and a fourth for another."""
    tenant = f"binchunk{uuid.uuid4().hex[:8]}:unit"
    other = f"binother{uuid.uuid4().hex[:8]}:unit"
    with _omni() as omni:
        with telemetry_without_export():
            pipeline = _pipeline(shared_vespa, tenant, omni.url)
            for name in ("harbour", "market", "tunnel"):
                asyncio.run(pipeline.process_video_async_with_strategies(videos[name]))
            other_pipeline = _pipeline(shared_vespa, other, omni.url)
            asyncio.run(
                other_pipeline.process_video_async_with_strategies(videos["island"])
            )
        _wait_for_count(shared_vespa, tenant, 8)
        _wait_for_count(shared_vespa, other, 1)
        QueryEncoderFactory._encoder_cache.clear()
        try:
            yield {"tenant": tenant, "other": other, "omni": omni}
        finally:
            QueryEncoderFactory._encoder_cache.clear()


def _client(config_manager):
    app = FastAPI()
    app.include_router(search_router.router, prefix="/search")
    app.dependency_overrides[search_router.get_config_manager_dependency] = lambda: (
        config_manager
    )
    app.dependency_overrides[search_router.get_schema_loader_dependency] = lambda: (
        FilesystemSchemaLoader(SCHEMAS_DIR)
    )
    return TestClient(app)


@pytest.fixture
def client(shared_vespa, corpus):
    async def tenant_is_registered(_tenant_id: str) -> None:
        return None

    with patch.object(search_router, "assert_tenant_exists", tenant_is_registered):
        with _client(_config_manager(shared_vespa, corpus["omni"].url)) as test_client:
            yield test_client


def _search(client, tenant: str, **extra) -> list[tuple]:
    """Each source the search returns with its best chunk's span."""
    response = client.post(
        "/search/",
        json={"query": QUERY, "profile": PROFILE, "tenant_id": tenant, **extra},
    )
    assert response.status_code == 200, response.text
    return [
        (
            row["source_id"],
            row["matched_segments"][0]["start_time"],
            row["matched_segments"][0]["end_time"],
        )
        for row in response.json()["results"]
    ]


def test_each_chunk_is_sent_as_its_frames_alone(corpus):
    assert sorted(corpus["omni"].clips) == sorted(
        (name, int(start), frames, ["video_url"])
        for name, frames_per_chunk in {
            "harbour": [30, 30, 30, 8],
            "market": [30, 11],
            "tunnel": [30, 2],
            "island": [31],
        }.items()
        for (start, _), frames in zip(CHUNKS[name], frames_per_chunk, strict=True)
    )


def test_a_chunk_is_stored_as_its_sign_bits_alone(shared_vespa, corpus):
    stored = _stored(shared_vespa, corpus["tenant"], "harbour")

    assert sorted(stored) == [f"harbour_seg_{index}" for index in range(4)]
    assert {
        doc_id: (
            fields["embedding_binary"],
            fields["start_time"],
            fields["end_time"],
        )
        for doc_id, fields in stored.items()
    } == {
        f"harbour_seg_{index}": (
            _sign_bits(_chunk_vector("harbour", int(start))),
            start,
            end,
        )
        for index, (start, end) in enumerate(CHUNKS["harbour"])
    }
    assert [len(fields["embedding_binary"]) for fields in stored.values()] == ([96] * 4)
    assert {name for fields in stored.values() for name in fields} == {
        "creation_timestamp",
        "embedding_binary",
        "end_time",
        "segment_id",
        "source_url",
        "start_time",
        "video_id",
        "video_title",
    }


def test_the_float_query_reranks_the_nearest_chunks(client, corpus):
    # Float query over the stored bits: tunnel loses 0.6, harbour's second
    # chunk 2, market 4. harbour's first chunk is as near in bits as its
    # second and loses 10.
    assert _search(client, corpus["tenant"]) == [
        ("tunnel", 0.0, 30.0),
        ("harbour", 29.0, 59.0),
        ("market", 0.0, 30.0),
    ]


def test_binary_ranking_alone_orders_by_hamming_distance(client, corpus):
    assert [
        source
        for source, _, _ in _search(client, corpus["tenant"], strategy="binary_binary")
    ] == ["harbour", "market", "tunnel"]


def test_another_tenants_chunks_are_never_returned(client, corpus):
    # island's first chunk is the query vector itself.
    assert _search(client, corpus["other"]) == [("island", 0.0, 30.5)]
    assert [source for source, _, _ in _search(client, corpus["tenant"])] == [
        "tunnel",
        "harbour",
        "market",
    ]


def test_searches_in_flight_together_return_what_they_return_alone(client, corpus):
    requests_ = [
        {"strategy": strategy, "top_k": top_k}
        for strategy in ("default", "binary_binary", "float_binary", "phased")
        for top_k in (1, 3)
    ]
    alone = [_search(client, corpus["tenant"], **request) for request in requests_]
    barrier = threading.Barrier(len(requests_))

    def run(request: dict):
        barrier.wait()
        return _search(client, corpus["tenant"], **request)

    with ThreadPoolExecutor(len(requests_)) as pool:
        together = list(pool.map(run, requests_))

    assert together == alone
    assert [len(result) for result in alone] == [1, 3] * 4


def test_a_chunk_stores_what_is_spoken_within_it(shared_vespa, videos, corpus):
    tenant = f"binspoken{uuid.uuid4().hex[:8]}:unit"

    async def tenant_is_registered(_tenant_id: str) -> None:
        return None

    with _omni() as omni, _speech_to_text() as asr, ScriptedVoiceDetector() as voice:
        config_manager = _config_manager(shared_vespa, omni.url, asr, voice.url)
        with telemetry_without_export():
            pipeline = _pipeline(shared_vespa, tenant, omni.url, config_manager)
            asyncio.run(pipeline.process_video_async_with_strategies(videos["lecture"]))
        _wait_for_count(shared_vespa, tenant, 2)

        assert {
            (fields["start_time"], fields["end_time"]): fields.get("audio_transcript")
            for fields in _stored(shared_vespa, tenant, "lecture").values()
        } == {(0.0, 30.0): "alpha bravo", (29.0, 40.0): "charlie"}

        try:
            with patch.object(
                search_router, "assert_tenant_exists", tenant_is_registered
            ):
                with _client(config_manager) as client:
                    found = {
                        word: _search(client, tenant, query=word, strategy="bm25_only")
                        for word in ("alpha", "charlie", "delta")
                    }
        finally:
            _config_manager(shared_vespa, corpus["omni"].url)
    assert found == {
        "alpha": [("lecture", 0.0, 30.0)],
        "charlie": [("lecture", 29.0, 40.0)],
        "delta": [],
    }


def _describing_pipeline(shared_vespa, tenant: str, omni, describer):
    return _pipeline(
        shared_vespa,
        tenant,
        omni.url,
        _config_manager(shared_vespa, omni.url, describer=describer.url),
        transcribe=False,
        describe=True,
    )


def _descriptions(shared_vespa, tenant: str, name: str) -> dict:
    return {
        (fields["start_time"], fields["end_time"]): fields.get("segment_description")
        for fields in _stored(shared_vespa, tenant, name).values()
    }


def test_a_chunk_stores_a_description_of_four_frames_spread_over_it(
    shared_vespa, videos, corpus
):
    tenant = f"bindescribed{uuid.uuid4().hex[:8]}:unit"

    async def tenant_is_registered(_tenant_id: str) -> None:
        return None

    with _omni() as omni, _describer() as describer:
        with telemetry_without_export():
            pipeline = _describing_pipeline(shared_vespa, tenant, omni, describer)
            asyncio.run(pipeline.process_video_async_with_strategies(videos["market"]))
        _wait_for_count(shared_vespa, tenant, 2)
        stored = _descriptions(shared_vespa, tenant, "market")
        try:
            with patch.object(
                search_router, "assert_tenant_exists", tenant_is_registered
            ):
                with _client(
                    _config_manager(shared_vespa, omni.url, describer=describer.url)
                ) as client:
                    found = {
                        word: _search(client, tenant, query=word, strategy="bm25_only")
                        for word in ("s11", "s38", "s99")
                    }
                    hits = client.post(
                        "/search/",
                        json={
                            "query": "s38",
                            "profile": PROFILE,
                            "tenant_id": tenant,
                            "strategy": "bm25_only",
                        },
                    ).json()["results"]
        finally:
            _config_manager(shared_vespa, corpus["omni"].url)

    # What the answer writer is given to cite for the hit.
    assert [(item.title, item.text) for item in found_items(hits)] == [
        ("market.mp4", "market frames s30 s33 s35 s38")
    ]
    assert stored == {
        (0.0, 30.0): "market frames s3 s11 s18 s26",
        (29.0, 40.0): "market frames s30 s33 s35 s38",
    }
    assert stored == _described("market")
    assert sorted(describer.requests, key=lambda sent: sent["seconds"]) == [
        {
            "model": _Describer.MODEL,
            "max_tokens": CHUNK_DESCRIPTION_MAX_TOKENS,
            "parts": ["text"] + ["image_url"] * 4,
            "text": CHUNK_DESCRIPTION_PROMPT.format(frames=4, seconds=seconds),
            "videos": ["market"],
            "seconds": shown,
        }
        for seconds, shown in ((30, [3, 11, 18, 26]), (11, [30, 33, 35, 38]))
    ]
    assert found == {
        "s11": [("market", 0.0, 30.0)],
        "s38": [("market", 29.0, 40.0)],
        "s99": [],
    }


def test_a_chunk_whose_sound_outlasts_its_picture_is_described_from_its_frames(
    shared_vespa, videos
):
    tenant = f"binsilentend{uuid.uuid4().hex[:8]}:unit"
    with _omni() as omni, _describer() as describer:
        with telemetry_without_export():
            pipeline = _describing_pipeline(shared_vespa, tenant, omni, describer)
            result = asyncio.run(
                pipeline.process_video_async_with_strategies(videos["pier"])
            )
        assert (result["status"], result.get("error")) == ("completed", None)
        _wait_for_count(shared_vespa, tenant, 2)
        stored = _descriptions(shared_vespa, tenant, "pier")

    # The second chunk's frames sit in the middle of the quarters of 29-36 s,
    # the part of the chunk that has a picture.
    assert stored == {
        (0.0, 30.0): "pier frames s3 s11 s18 s26",
        (29.0, 40.0): "pier frames s29 s31 s33 s35",
    }
    assert sorted((sent["text"], sent["seconds"]) for sent in describer.requests) == [
        (CHUNK_DESCRIPTION_PROMPT.format(frames=4, seconds=30), [3, 11, 18, 26]),
        (CHUNK_DESCRIPTION_PROMPT.format(frames=4, seconds=7), [29, 31, 33, 35]),
    ]


def _chunk_describer(describer) -> ChunkDescriptionProcessor:
    return ChunkDescriptionProcessor(
        logging.getLogger("test_binary_chunk_profile"),
        endpoint=f"{describer.url}/v1",
        service_name="vllm_llm_student",
    )


def test_a_chunk_after_the_last_frame_fails_naming_it(videos):
    with _describer() as describer:
        with pytest.raises(ChunkDescriptionError) as failure:
            _chunk_describer(describer).describe_chunks(
                videos["pier"],
                [
                    {"segment_id": 0, "start_time": 0.0, "end_time": 30.0},
                    {"segment_id": 1, "start_time": 37.0, "end_time": 40.0},
                ],
            )
        sent = [request["seconds"] for request in describer.requests]

    assert str(failure.value) == (
        "1 of 2 chunks of pier.mkv were not described: segment 1 (37-40s): "
        "ChunkDescriptionError: no picture in 37-40s of pier.mkv: its last "
        "frame ends at 36.0s"
    )
    assert sent == [[3, 11, 18, 26]]


def test_a_file_without_video_frames_fails_before_any_chunk_is_sent(tmp_path):
    sound = tmp_path / "sound.m4a"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=5",
            str(sound),
        ],
        check=True,
    )
    with _describer() as describer:
        with pytest.raises(ChunkDescriptionError) as failure:
            _chunk_describer(describer).describe_chunks(
                sound, [{"segment_id": 0, "start_time": 0.0, "end_time": 5.0}]
            )
        sent = list(describer.requests)

    assert str(failure.value) == f"no video frames in {sound}: ffprobe listed none"
    assert sent == []


def test_a_chunk_that_is_not_described_fails_the_video_naming_it(shared_vespa, videos):
    tenant = f"binundescribed{uuid.uuid4().hex[:8]}:unit"

    def ingest(pipeline, name: str) -> tuple:
        result = asyncio.run(pipeline.process_video_async_with_strategies(videos[name]))
        return (
            result["status"],
            result["error_type"],
            result["transient"],
            result["error"].split(" (Context: ")[0],
        )

    with _omni() as omni, _describer() as describer:
        with telemetry_without_export():
            pipeline = _describing_pipeline(shared_vespa, tenant, omni, describer)

            describer.fail = {("market", 30)}
            overloaded = ingest(pipeline, "market")
            attempts = sorted(sent["seconds"][0] for sent in describer.requests)
            after_failure = _stored(shared_vespa, tenant, "market")

            describer.fail, describer.empty = set(), {("market", 3)}
            wordless = ingest(pipeline, "market")

            describer.empty = set()
            asyncio.run(pipeline.process_video_async_with_strategies(videos["market"]))
            _wait_for_count(shared_vespa, tenant, 2)
            described = _descriptions(shared_vespa, tenant, "market")

            describer.close()
            closed = ingest(pipeline, "tunnel")

    assert overloaded == (
        "failed",
        "ContentProcessingError",
        True,
        "Description generation failed: 1 of 2 chunks of market.mp4 were not "
        "described: segment 1 (29-40s): HTTPError: vllm_llm_student at "
        f'{describer.url} answered 503: {{"error": "describer overloaded"}}',
    )
    assert (attempts, after_failure) == ([3, 30, 30], {})
    assert wordless == (
        "failed",
        "ContentProcessingError",
        False,
        "Description generation failed: 1 of 2 chunks of market.mp4 were not "
        "described: segment 0 (0-30s): ChunkDescriptionError: vllm_llm_student at "
        f"{describer.url} wrote no description",
    )
    assert described == _described("market")
    assert closed[:3] == ("failed", "ContentProcessingError", True)
    assert closed[3].startswith(
        "Description generation failed: 2 of 2 chunks of tunnel.mp4 were not "
        "described: segment 0 (0-30s): ConnectionError: "
    )
    assert _stored(shared_vespa, tenant, "tunnel") == {}


def test_a_videos_chunks_are_described_two_at_a_time(shared_vespa, videos):
    tenant = f"binpaired{uuid.uuid4().hex[:8]}:unit"
    with _omni() as omni, _describer() as describer:
        # Each request waits for a second one to be in flight with it, then
        # long enough for a third to arrive were one sent.
        describer.gate = threading.Barrier(2, timeout=120)
        describer.hold = 3.0
        with telemetry_without_export():
            pipeline = _describing_pipeline(shared_vespa, tenant, omni, describer)
            asyncio.run(pipeline.process_video_async_with_strategies(videos["harbour"]))
        _wait_for_count(shared_vespa, tenant, 4)

        assert _descriptions(shared_vespa, tenant, "harbour") == {
            (0.0, 30.0): "harbour frames s3 s11 s18 s26",
            (29.0, 59.0): "harbour frames s32 s40 s47 s55",
            (58.0, 88.0): "harbour frames s61 s69 s76 s84",
            (87.0, 95.0): "harbour frames s88 s90 s92 s94",
        }
    assert (describer.most_in_flight, len(describer.requests)) == (2, 4)


def _dead_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_a_down_embedder_fails_the_search_naming_the_service(shared_vespa, corpus):
    tenant = f"bindown{uuid.uuid4().hex[:8]}:unit"
    down = _config_manager(shared_vespa, f"http://127.0.0.1:{_dead_port()}")
    deploy_tenant_schema(
        shared_vespa, tenant_id=tenant, base_schema_name=PROFILE, config_manager=down
    )

    async def tenant_is_registered(_tenant_id: str) -> None:
        return None

    # The process's search backend reads the config manager it was built with.
    BackendRegistry._backend_instances.clear()
    try:
        with patch.object(search_router, "assert_tenant_exists", tenant_is_registered):
            with _client(down) as client:
                response = client.post(
                    "/search/",
                    json={"query": QUERY, "profile": PROFILE, "tenant_id": tenant},
                )
    finally:
        BackendRegistry._backend_instances.clear()
        _config_manager(shared_vespa, corpus["omni"].url)

    assert (
        response.status_code,
        response.headers.get("Retry-After"),
    ) == (503, str(QUERY_ENCODER_RETRY_AFTER_S)), response.text
    assert response.json() == {
        "detail": {
            "error": QUERY_ENCODER_UNAVAILABLE,
            "dependency": "query_encoder",
            "profile": PROFILE,
            "strategy": None,
            "service": "vllm_omni_embed",
            "failure": "InferenceServiceUnavailableError",
            "retry_after_s": QUERY_ENCODER_RETRY_AFTER_S,
            "message": (
                f"The query encoder for profile '{PROFILE}' is unavailable: "
                "inference service 'vllm_omni_embed' did not serve the request "
                "(InferenceServiceUnavailableError). "
                f"Retry after {QUERY_ENCODER_RETRY_AFTER_S}s."
            ),
        }
    }


def _generator(shared_vespa, tenant: str, endpoint: str):
    config_manager = _config_manager(shared_vespa, endpoint)
    deploy_tenant_schema(
        shared_vespa,
        tenant_id=tenant,
        base_schema_name=PROFILE,
        config_manager=config_manager,
    )
    backend = BackendRegistry.get_instance().get_ingestion_backend(
        name="vespa",
        tenant_id=tenant,
        config={
            "backend": {
                "url": "http://localhost",
                "port": shared_vespa["http_port"],
                "config_port": shared_vespa["config_port"],
            }
        },
        config_manager=config_manager,
        schema_loader=FilesystemSchemaLoader(SCHEMAS_DIR),
    )
    return embedding_generator_impl.EmbeddingGeneratorImpl(
        {**_shipped_profile(), "remote_inference_url": endpoint},
        backend_client=backend,
    )


def _embed(generator, video: Path, name: str):
    return generator.generate_embeddings(
        {
            "video_id": name,
            "video_path": str(video),
            "segments": [
                {"start_time": start, "end_time": end} for start, end in CHUNKS[name]
            ],
        },
        Path(tempfile.gettempdir()),
    )


def test_a_chunk_that_fails_is_named_and_a_second_run_completes_the_video(
    shared_vespa, videos
):
    tenant = f"binfail{uuid.uuid4().hex[:8]}:unit"
    with _omni() as omni:
        generator = _generator(shared_vespa, tenant, omni.url)
        omni.fail = {("harbour", 58)}
        failed = _embed(generator, videos["harbour"], "harbour")
        after_failure = sorted(_stored(shared_vespa, tenant, "harbour"))
        omni.fail = set()
        retried = _embed(generator, videos["harbour"], "harbour")

    assert [(error["segment_id"], error["error_type"]) for error in failed.errors] == [
        ("harbour_seg_2", "HTTPError")
    ]
    assert failed.errors[0]["error"].startswith(
        f"Time segment embedding failed for {videos['harbour']}: "
        f"InferenceServiceUnavailableError: vllm_omni_embed at {omni.url} "
        'failed (503): {"error": "omni embed overloaded"}'
    )
    assert (failed.documents_fed, after_failure) == (
        3,
        ["harbour_seg_0", "harbour_seg_1", "harbour_seg_3"],
    )
    assert (retried.documents_fed, retried.errors) == (4, [])
    stored = _stored(shared_vespa, tenant, "harbour")
    assert {
        doc_id: fields["embedding_binary"] for doc_id, fields in stored.items()
    } == {
        f"harbour_seg_{index}": _sign_bits(_chunk_vector("harbour", int(start)))
        for index, (start, _) in enumerate(CHUNKS["harbour"])
    }


def test_one_video_embedded_four_times_at_once_is_stored_once(shared_vespa, videos):
    tenant = f"binsame{uuid.uuid4().hex[:8]}:unit"
    with _omni() as omni:
        generator = _generator(shared_vespa, tenant, omni.url)
        # Every run's first chunk waits until all four are in flight.
        omni.gate = threading.Barrier(4, timeout=120)

        def run(_):
            result = _embed(generator, videos["market"], "market")
            return result.documents_fed, result.errors

        with ThreadPoolExecutor(4) as pool:
            first = pool.submit(run, 0)
            others = [pool.submit(run, slot) for slot in range(1, 4)]
            outcomes = [first.result(), *(future.result() for future in others)]

    assert outcomes == [(2, [])] * 4
    assert sorted(omni.clips) == sorted(
        [("market", 0, 30, ["video_url"]), ("market", 29, 11, ["video_url"])] * 4
    )
    _wait_for_count(shared_vespa, tenant, 2)
    stored = _stored(shared_vespa, tenant, "market")
    assert {
        doc_id: fields["embedding_binary"] for doc_id, fields in stored.items()
    } == {
        f"market_seg_{index}": _sign_bits(_chunk_vector("market", int(start)))
        for index, (start, _) in enumerate(CHUNKS["market"])
    }
