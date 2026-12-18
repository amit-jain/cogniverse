"""Round-trip: AudioEmbeddingGenerator's remote path ↔ clap_embed sidecar.

Runs the real sidecar app over HTTP (uvicorn thread) with a deterministic
CLAP stand-in, and drives the real client serialisation: file-path bytes,
in-memory array → WAV, and text queries. The boundary under test is the
HTTP contract — request shapes, audio decode/resample, exact 512-dim
responses (audio unit-norm, text as the model emits it) — which the
in-process unit tests cannot prove.
"""

import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import requests
from cogniverse_cli.modal_inference.servers import clap as clap_embed_server
from transformers.modeling_outputs import BaseModelOutputWithPooling

from cogniverse_core.common.models.audio_embedding_generator import (
    AudioEmbeddingGenerator,
)
from tests.utils.voice_detector import amplitude_detector, loaded_detector

pytestmark = pytest.mark.integration


class _FakeTensor:
    def __init__(self, arr):
        self._arr = arr

    def squeeze(self):
        return _FakeTensor(np.squeeze(self._arr))

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


def _features(arr):
    """The ClapModel feature-method result: the projection in pooler_output."""
    return BaseModelOutputWithPooling(pooler_output=_FakeTensor(arr))


class _FakeClapModel:
    def get_audio_features(self, **_kw):
        return _features(np.full((1, 512), 0.25, dtype=np.float32))

    def get_text_features(self, **_kw):
        return _features(np.full((1, 512), -0.5, dtype=np.float32))


class _FakeClapProcessor:
    def __init__(self):
        self.audio_calls = []
        self.text_calls = []

    def __call__(
        self, *, audio=None, text=None, sampling_rate=None, return_tensors, padding=None
    ):
        if audio is not None:
            self.audio_calls.append((np.asarray(audio), sampling_rate))
        if text is not None:
            self.text_calls.append(text)
        return {}


# The stand-in's constant 0.25 audio vector, as the sidecar returns it:
# scaled to unit norm, then received as float32.
_UNIT_AUDIO_VECTOR = [np.float32(1 / np.sqrt(512)).item()] * 512


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def clap_sidecar():
    """The real sidecar module served over real HTTP, model stubbed."""
    import uvicorn

    mod = clap_embed_server
    mod._MODEL = _FakeClapModel()
    mod._PROCESSOR = _FakeClapProcessor()
    mod._VOICE_MODELS = loaded_detector(amplitude_detector())
    mod._RECEIVED_AUTHORIZATIONS = []
    app = mod.build_app(mod.ClapEmbedConfig())

    @app.middleware("http")
    async def capture_authorization(request, call_next):
        if request.url.path.startswith("/embed/"):
            mod._RECEIVED_AUTHORIZATIONS.append(request.headers.get("Authorization"))
        return await call_next(request)

    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 30
    last_answer = "no answer"
    while time.time() < deadline:
        try:
            health = requests.get(f"{base_url}/health", timeout=2)
            if health.status_code == 200:
                break
            last_answer = f"HTTP {health.status_code}: {health.text}"
        except requests.ConnectionError as exc:
            last_answer = f"{type(exc).__name__}: {exc}"
        time.sleep(0.2)
    else:
        mod._VOICE_MODELS = None
        pytest.fail(f"clap_embed sidecar did not come up within 30s ({last_answer})")

    try:
        yield {"url": base_url, "module": mod}
    finally:
        mod._VOICE_MODELS = None
        server.should_exit = True
        thread.join(timeout=5)


def test_remote_text_embedding_round_trip(clap_sidecar):
    gen = AudioEmbeddingGenerator(clap_endpoint_url=clap_sidecar["url"])
    vec = gen.generate_acoustic_text_embedding("rain on a tin roof")
    assert vec.dtype == np.float32
    assert vec.shape == (512,)
    assert vec.tolist() == [-0.5] * 512


def test_remote_audio_path_round_trip(clap_sidecar, tmp_path):
    import soundfile as sf

    sr = 16000
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False)
    wav = tmp_path / "tone.wav"
    sf.write(wav, (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), sr)

    gen = AudioEmbeddingGenerator(clap_endpoint_url=clap_sidecar["url"])
    vec = gen.generate_acoustic_embedding(audio_path=wav)
    assert vec.tolist() == _UNIT_AUDIO_VECTOR

    # The sidecar must have resampled the 0.5 s 16 kHz file to 48 kHz mono.
    audio_arr, sampling_rate = clap_sidecar["module"]._PROCESSOR.audio_calls[-1]
    assert sampling_rate == 48000
    assert audio_arr.shape == (24000,)


def test_remote_audio_array_round_trip(clap_sidecar):
    sr = 48000
    tone = (0.2 * np.sin(2 * np.pi * 220 * np.linspace(0, 0.25, sr // 4))).astype(
        np.float32
    )

    gen = AudioEmbeddingGenerator(clap_endpoint_url=clap_sidecar["url"])
    vec = gen.generate_acoustic_embedding(audio_array=tone, sample_rate=sr)
    assert vec.tolist() == _UNIT_AUDIO_VECTOR

    audio_arr, sampling_rate = clap_sidecar["module"]._PROCESSOR.audio_calls[-1]
    assert sampling_rate == 48000
    assert audio_arr.shape == (sr // 4,)


def test_concurrent_text_calls_share_one_authenticated_client(clap_sidecar):
    token = "modal-clap-key"
    module = clap_sidecar["module"]
    module._RECEIVED_AUTHORIZATIONS.clear()
    module._PROCESSOR.text_calls.clear()
    generator = AudioEmbeddingGenerator(
        clap_endpoint_url=clap_sidecar["url"],
        clap_headers={"Authorization": f"Bearer {token}"},
    )
    callers = threading.Barrier(12)
    texts = [f"acoustic query {index}" for index in range(12)]

    def encode(text):
        callers.wait(timeout=5)
        vector = generator.generate_acoustic_text_embedding(text)
        return id(generator._get_http_client()), vector.tolist()

    with ThreadPoolExecutor(max_workers=12) as executor:
        results = list(executor.map(encode, texts))

    assert not callers.broken
    assert {client_id for client_id, _ in results} == {id(generator._http_client)}
    assert [vector for _, vector in results] == [[-0.5] * 512] * 12
    assert module._RECEIVED_AUTHORIZATIONS == [f"Bearer {token}"] * 12
    assert sorted(module._PROCESSOR.text_calls) == sorted([[text] for text in texts])
    generator.close()
    assert generator._http_client is None


def test_connection_refusal_includes_endpoint_without_credential():
    token = "modal-clap-key"
    refused_url = f"http://127.0.0.1:{_free_port()}"
    generator = AudioEmbeddingGenerator(
        clap_endpoint_url=refused_url,
        clap_headers={"Authorization": f"Bearer {token}"},
    )

    with pytest.raises(RuntimeError) as caught:
        generator.generate_acoustic_text_embedding("rain")

    message = str(caught.value)
    assert message.startswith(
        f"CLAP request to {refused_url}/embed/text failed: ConnectionError:"
    )
    assert "Connection refused" in message
    assert token not in message


def _audio_generator(clap_url, tmp_path):
    """The production embedding generator for an audio profile bound to CLAP."""
    import logging

    from cogniverse_runtime.ingestion.processors.embedding_generator.embedding_generator_impl import (  # noqa: E501
        EmbeddingGeneratorImpl,
    )

    generator = object.__new__(EmbeddingGeneratorImpl)
    generator.logger = logging.getLogger("test_clap_contract")
    generator.profile_config = {
        "embedding_model": "laion/clap-htsat-unfused",
        "acoustic_endpoint_url": clap_url,
    }
    generator.colbert_model = _UnreachedEncoder()
    generator.model_name = "lightonai/LateOn"
    fed = []
    generator._feed_documents = lambda docs, errors=None: (fed.extend(docs), len(docs))[
        1
    ]
    return generator, fed


class _UnreachedEncoder:
    """Stands in for the semantic encoder the acoustic failure precedes."""

    def encode(self, texts, is_query=False):
        raise AssertionError("semantic encoding must not run after CLAP fails")

    def text_windows(self, texts):
        raise AssertionError("windowing must not run after CLAP fails")


def test_configured_clap_outage_fails_the_audio_document(tmp_path):
    """A profile that binds clap_embed indexes no audio document without it."""
    refused_url = f"http://127.0.0.1:{_free_port()}"
    generator, fed = _audio_generator(refused_url, tmp_path)
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"RIFF")

    result = generator._process_audio_segments(
        video_data={
            "video_id": "outage",
            "transcript": {"full_text": "a bell rings twice"},
        },
        segments=[{"path": str(clip), "audio_id": "outage", "filename": "clip.wav"}],
    )

    assert (
        result.total_documents,
        result.documents_processed,
        result.documents_fed,
    ) == (1, 0, 0)
    assert len(result.errors) == 1
    assert (result.errors[0]["segment_id"], result.errors[0]["error_type"]) == (
        "outage_outage",
        "ConnectionError",
    )
    assert result.errors[0]["error"].startswith(
        f"CLAP request to {refused_url}/embed/audio failed: ConnectionError:"
    )
    assert "Connection refused" in result.errors[0]["error"]
    assert fed == []
