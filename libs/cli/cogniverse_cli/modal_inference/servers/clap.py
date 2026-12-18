"""FastAPI sidecar serving CLAP acoustic embeddings and voice detection.

Two embedding endpoints, one joint audio-text space (CLAP is trained
contrastively, so text vectors are directly comparable to audio ones):

* ``POST /embed/audio`` — body ``{"audio_b64": "..."}`` (an audio file's
  raw bytes, any libsndfile-readable container). Returns
  ``{"vec": [512 floats]}`` from ``ClapModel.get_audio_features``.
* ``POST /embed/text`` — body ``{"text": "..."}``. Returns the matching
  512-dim text vector from ``get_text_features`` — used by the
  audio-analysis agent to encode acoustic-mode queries.
* ``POST /detect/voice`` — body ``{"audio_b64": "..."}`` (one transcription
  chunk: 16 kHz mono WAV of at most 30 s). Returns ``{"heard": "none" |
  "voice" | "speech", "voiced_s", "clear_s", "event_share", "rule"}`` from
  Silero VAD and FireRedVAD's audio event model; see ``classify_voice``.
* ``GET /detect/voice/rule`` — the rule the answers are made under: its
  digest ``rule`` and the limits, library versions and event model files the
  digest covers. Any change to one of them changes ``rule``.
* ``GET /health`` — readiness probe that loads every model.

Preprocessing mirrors the in-process generator byte-for-byte: audio is
loaded via ``librosa.load(sr=48000, mono=True)`` before ClapProcessor.

One process. Model dependencies remain lazy imports so Modal operators can
load this module without importing model runtimes locally.
"""

import argparse
import base64
import hashlib
import io
import json
import logging
import os
import tempfile
import threading
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Dict, List, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger("clap_embed_server")
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)


class AudioEmbedRequest(BaseModel):
    audio_b64: str = Field(
        ...,
        description=(
            "Base64-encoded audio file bytes (WAV/FLAC/OGG — anything "
            "libsndfile reads)."
        ),
    )


class TextEmbedRequest(BaseModel):
    text: str = Field(..., description="Query text to embed into CLAP space.")


class EmbedResponse(BaseModel):
    vec: List[float] = Field(
        ..., description="512-dim CLAP embedding (joint audio-text space)."
    )


class VoiceDetectRequest(BaseModel):
    audio_b64: str = Field(
        ..., description="Base64-encoded 16 kHz mono WAV of at most 30 s."
    )


class VoiceDetectResponse(BaseModel):
    heard: Literal["none", "voice", "speech"] = Field(
        ...,
        description=(
            "none: no voice; voice: a voice with little clear speech; "
            "speech: clear speech."
        ),
    )
    voiced_s: float = Field(..., description="Seconds the VAD scored 0.5 or more.")
    clear_s: float = Field(..., description="Seconds the VAD scored 0.8 or more.")
    event_share: float = Field(
        ...,
        description="Share of the audio the event model hears speech or singing in.",
    )
    rule: str = Field(..., description="Digest of the rule the answer was made under.")


class VoiceRuleResponse(BaseModel):
    rule: str = Field(
        ..., description="16 hex digits over the three fields below, keys sorted."
    )
    limits: Dict[str, float] = Field(
        ..., description="Every limit an answer is counted and levelled with."
    )
    libraries: Dict[str, str] = Field(
        ..., description="Installed version of each library an answer comes from."
    )
    event_model_sha256: Dict[str, str] = Field(
        ..., description="SHA-256 of each event model file."
    )


@dataclass(frozen=True)
class ClapEmbedConfig:
    model_name: str = "laion/clap-htsat-unfused"
    model_revision: str = "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a"
    sample_rate: int = 48000
    device: str = "cpu"
    host: str = "0.0.0.0"
    port: int = 8080
    # Holds FireRedVAD's audio event model: model.pth.tar and cmvn.ark.
    voice_event_model_dir: str = "/opt/voice-events"


_MODEL = None
_PROCESSOR = None
_MODEL_LOCK = threading.Lock()

# (Silero VAD, FireRedVAD feature extractor, FireRedVAD event model, the
# VoiceRuleResponse they answer under).
_VOICE_MODELS = None
_VOICE_LOAD_LOCK = threading.Lock()
# Silero carries its recurrent state on the model between windows.
_VAD_LOCK = threading.Lock()

VOICE_SAMPLE_RATE = 16000
VOICE_MAX_SECONDS = 30
# Silero scores one window of this length at a time.
VAD_WINDOW_S = 0.032
VOICED_PROBABILITY = 0.5
CLEAR_PROBABILITY = 0.8
# The event model scores a frame every 10 ms, each track averaged over this
# many frames; a frame counts at the model's own speech and singing levels.
EVENT_FRAME_S = 0.01
EVENT_SMOOTHING_FRAMES = 5
EVENT_SPEECH_PROBABILITY = 0.4
EVENT_SINGING_PROBABILITY = 0.5
# A chunk with no more voiced time and no larger event share than these
# carries no voice; one with more clear time than SPEECH_MIN_CLEAR_S carries
# clear speech. On 1,343 labelled chunks every real transcript was heard,
# 146 of 162 invented ones were not, and no chunk whose transcription failed
# was heard as clear speech.
NONE_MAX_VOICED_S = 0.128
NONE_MAX_EVENT_SHARE = 0.35
SPEECH_MIN_CLEAR_S = 2.0
VOICE_RULE_LIMITS = (
    "VOICE_SAMPLE_RATE",
    "VOICE_MAX_SECONDS",
    "VAD_WINDOW_S",
    "VOICED_PROBABILITY",
    "CLEAR_PROBABILITY",
    "EVENT_FRAME_S",
    "EVENT_SMOOTHING_FRAMES",
    "EVENT_SPEECH_PROBABILITY",
    "EVENT_SINGING_PROBABILITY",
    "NONE_MAX_VOICED_S",
    "NONE_MAX_EVENT_SHARE",
    "SPEECH_MIN_CLEAR_S",
)
# The libraries holding the VAD, the event model's code and its features.
VOICE_RULE_LIBRARIES = ("silero-vad", "fireredvad", "kaldi-native-fbank")
VOICE_EVENT_MODEL_FILES = ("model.pth.tar", "cmvn.ark")


def _load_model(cfg: ClapEmbedConfig):
    """Load CLAP lazily on first request.

    Readiness and inference share this path, so a pod cannot join its Service
    until the pinned processor and model are usable. The lock serialises
    concurrent first requests so only one downloads/deserialises the
    checkpoint.
    """
    global _MODEL, _PROCESSOR
    if _MODEL is not None:
        return _MODEL, _PROCESSOR
    with _MODEL_LOCK:
        if _MODEL is not None:
            return _MODEL, _PROCESSOR
        transformers = import_module("transformers")

        logger.info(
            "Loading CLAP model=%s revision=%s device=%s (cold start)",
            cfg.model_name,
            cfg.model_revision,
            cfg.device,
        )
        processor = transformers.ClapProcessor.from_pretrained(
            cfg.model_name,
            revision=cfg.model_revision,
        )
        model = transformers.ClapModel.from_pretrained(
            cfg.model_name,
            revision=cfg.model_revision,
        )
        model.to(cfg.device)
        model.eval()
        _PROCESSOR = processor
        _MODEL = model
        logger.info("CLAP ready")
        return model, processor


def voice_rule(model_dir: Path) -> VoiceRuleResponse:
    """The rule answers are made under with the event model in ``model_dir``."""
    metadata = import_module("importlib.metadata")
    identity = {
        "limits": {name: float(globals()[name]) for name in VOICE_RULE_LIMITS},
        "libraries": {name: metadata.version(name) for name in VOICE_RULE_LIBRARIES},
        "event_model_sha256": {
            name: hashlib.sha256((model_dir / name).read_bytes()).hexdigest()
            for name in VOICE_EVENT_MODEL_FILES
        },
    }
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    return VoiceRuleResponse(rule=digest, **identity)


def _load_voice_models(cfg: ClapEmbedConfig):
    """Load the voice detector's models and its rule lazily, once.

    The event model's checkpoint is read as tensors plus its argument
    namespace only, so a checkpoint carrying code is refused.
    """
    global _VOICE_MODELS
    if _VOICE_MODELS is not None:
        return _VOICE_MODELS
    with _VOICE_LOAD_LOCK:
        if _VOICE_MODELS is not None:
            return _VOICE_MODELS
        torch = import_module("torch")
        model_dir = Path(cfg.voice_event_model_dir)
        logger.info("Loading voice detector from %s (cold start)", model_dir)
        with torch.serialization.safe_globals([argparse.Namespace]):
            package = torch.load(
                model_dir / "model.pth.tar", map_location="cpu", weights_only=True
            )
        events = import_module("fireredvad.core.detect_model").DetectModel(
            package["args"]
        )
        events.load_state_dict(package["model_state_dict"], strict=True)
        events.eval()
        features = import_module("fireredvad.core.audio_feat").AudioFeat(
            str(model_dir / "cmvn.ark")
        )
        vad = import_module("silero_vad").load_silero_vad()
        _VOICE_MODELS = (vad, features, events, voice_rule(model_dir))
        logger.info("Voice detector ready")
        return _VOICE_MODELS


def classify_voice(
    window_probabilities, event_probabilities, duration_s: float, rule: str
) -> VoiceDetectResponse:
    """What a chunk of ``duration_s`` seconds carries, answered under ``rule``.

    ``window_probabilities`` are the VAD's speech probabilities, one per
    ``VAD_WINDOW_S``; ``event_probabilities`` are the event model's
    ``(frames, 3)`` speech, singing and music probabilities, one row per
    ``EVENT_FRAME_S``.
    """
    np = import_module("numpy")

    windows = np.asarray(window_probabilities).reshape(-1)
    voiced_s = round(int((windows >= VOICED_PROBABILITY).sum()) * VAD_WINDOW_S, 3)
    clear_s = round(int((windows >= CLEAR_PROBABILITY).sum()) * VAD_WINDOW_S, 3)

    def smoothed(track):
        if len(track) < EVENT_SMOOTHING_FRAMES:
            return track
        return np.convolve(
            track,
            np.ones(EVENT_SMOOTHING_FRAMES) / EVENT_SMOOTHING_FRAMES,
            mode="same",
        )

    events = np.asarray(event_probabilities).reshape(-1, 3)
    event_frames = int(
        (
            (smoothed(events[:, 0]) >= EVENT_SPEECH_PROBABILITY)
            | (smoothed(events[:, 1]) >= EVENT_SINGING_PROBABILITY)
        ).sum()
    )
    event_share = (
        round(event_frames * EVENT_FRAME_S / duration_s, 4) if duration_s else 0.0
    )

    if voiced_s <= NONE_MAX_VOICED_S and event_share <= NONE_MAX_EVENT_SHARE:
        heard = "none"
    elif clear_s > SPEECH_MIN_CLEAR_S:
        heard = "speech"
    else:
        heard = "voice"
    return VoiceDetectResponse(
        heard=heard,
        voiced_s=voiced_s,
        clear_s=clear_s,
        event_share=event_share,
        rule=rule,
    )


def _coerce_512(vec) -> List[float]:
    """Squeeze to a flat 512-dim list, padding/truncating defensively —
    the same guard the in-process generator applied."""
    np = import_module("numpy")

    arr = np.asarray(vec, dtype=np.float32).squeeze()
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    if arr.shape[0] != 512:
        logger.warning("CLAP embedding has %s dims, expected 512", arr.shape[0])
        if arr.shape[0] > 512:
            arr = arr[:512]
        else:
            arr = np.concatenate([arr, np.zeros(512 - arr.shape[0], arr.dtype)])
    return [float(v) for v in arr]


# CLAP crops anything longer than its 10 s input at random, so a clip is
# embedded as fixed windows of at most this length and their mean.
WINDOW_SECONDS = 10.0


def audio_windows(
    duration_s: float, window_s: float = WINDOW_SECONDS
) -> List[tuple[float, float]]:
    """Consecutive ``[start, end)`` windows from 0 s, the last one shorter."""
    windows = []
    start = 0.0
    while start < duration_s:
        end = min(start + window_s, duration_s)
        windows.append((start, end))
        start = end
    return windows


def _decode_audio(audio_b64: str, sample_rate: int):
    """Decode request bytes to a mono float array at the target rate —
    mirrors ``librosa.load(path, sr=..., mono=True)`` exactly."""
    try:
        raw = base64.b64decode(audio_b64, validate=True)
    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=400, detail=f"audio_b64 decode failed: {exc}"
        ) from exc

    librosa = import_module("librosa")

    suffix = ".audio"
    with tempfile.NamedTemporaryFile(suffix=suffix) as fh:
        fh.write(raw)
        fh.flush()
        try:
            audio_array, _sr = librosa.load(fh.name, sr=sample_rate, mono=True)
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"audio decode failed: {exc}"
            ) from exc
    return audio_array


def _decode_voice_chunk(audio_b64: str):
    """Decode request bytes to the int16 samples of one 16 kHz mono chunk."""
    try:
        raw = base64.b64decode(audio_b64, validate=True)
    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=400, detail=f"audio_b64 decode failed: {exc}"
        ) from exc

    soundfile = import_module("soundfile")

    try:
        samples, rate = soundfile.read(io.BytesIO(raw), dtype="int16", always_2d=True)
    except soundfile.LibsndfileError as exc:
        raise HTTPException(
            status_code=400, detail=f"audio decode failed: {exc.error_string}"
        ) from exc
    channels = samples.shape[1]
    if rate != VOICE_SAMPLE_RATE or channels != 1:
        raise HTTPException(
            status_code=400,
            detail=(
                f"voice detection takes {VOICE_SAMPLE_RATE} Hz mono audio, got "
                f"{rate} Hz with {channels} channel{'' if channels == 1 else 's'}"
            ),
        )
    if len(samples) > VOICE_MAX_SECONDS * VOICE_SAMPLE_RATE:
        raise HTTPException(
            status_code=400,
            detail=(
                f"voice detection takes at most {VOICE_MAX_SECONDS} s of audio, "
                f"got {len(samples) / VOICE_SAMPLE_RATE:.2f} s"
            ),
        )
    return samples[:, 0]


def _inputs_to_device(inputs, device: str):
    if hasattr(inputs, "to"):
        return inputs.to(device)
    return {
        name: value.to(device) if hasattr(value, "to") else value
        for name, value in inputs.items()
    }


def _model_error(
    cfg: ClapEmbedConfig,
    operation: str,
    status_code: int,
    exc: Exception,
) -> HTTPException:
    return HTTPException(
        status_code=status_code,
        detail=(
            f"clap_embed: model {cfg.model_name} {operation} failed "
            f"({type(exc).__name__}): {exc}"
        ),
    )


def _voice_error(operation: str, status_code: int, exc: Exception) -> HTTPException:
    return HTTPException(
        status_code=status_code,
        detail=(
            f"clap_embed: voice detector {operation} failed "
            f"({type(exc).__name__}): {exc}"
        ),
    )


def build_app(cfg: ClapEmbedConfig) -> FastAPI:
    app = FastAPI(title="cogniverse clap-embed sidecar", version="1.0.0")

    @app.get("/health")
    def health() -> dict:
        try:
            _load_model(cfg)
        except Exception as exc:
            raise _model_error(cfg, "load", 503, exc) from exc
        try:
            _load_voice_models(cfg)
        except Exception as exc:
            raise _voice_error("load", 503, exc) from exc
        return {
            "status": "ready",
            "model": cfg.model_name,
            "model_revision": cfg.model_revision,
        }

    @app.post("/embed/audio", response_model=EmbedResponse)
    def embed_audio(req: AudioEmbedRequest) -> EmbedResponse:
        audio_array = _decode_audio(req.audio_b64, cfg.sample_rate)
        try:
            model, processor = _load_model(cfg)
        except Exception as exc:
            raise _model_error(cfg, "load", 503, exc) from exc

        torch = import_module("torch")
        np = import_module("numpy")

        duration = len(audio_array) / cfg.sample_rate
        if duration <= 0:
            raise HTTPException(status_code=400, detail="audio has no samples")
        try:
            window_vectors = []
            for start, end in audio_windows(duration):
                window = audio_array[
                    round(start * cfg.sample_rate) : round(end * cfg.sample_rate)
                ]
                inputs = _inputs_to_device(
                    processor(
                        audio=window,
                        sampling_rate=cfg.sample_rate,
                        return_tensors="pt",
                    ),
                    cfg.device,
                )
                with torch.no_grad():
                    audio_embeds = model.get_audio_features(**inputs).pooler_output
                vector = np.asarray(
                    _coerce_512(audio_embeds.squeeze().cpu().numpy()), dtype=np.float64
                )
                window_vectors.append(vector / np.linalg.norm(vector))
            mean = np.mean(window_vectors, axis=0)
            return EmbedResponse(vec=[float(v) for v in mean / np.linalg.norm(mean)])
        except Exception as exc:
            raise _model_error(cfg, "inference", 500, exc) from exc

    @app.post("/embed/text", response_model=EmbedResponse)
    def embed_text(req: TextEmbedRequest) -> EmbedResponse:
        try:
            model, processor = _load_model(cfg)
        except Exception as exc:
            raise _model_error(cfg, "load", 503, exc) from exc

        torch = import_module("torch")

        try:
            inputs = _inputs_to_device(
                processor(text=[req.text], return_tensors="pt", padding=True),
                cfg.device,
            )
            with torch.no_grad():
                text_embeds = model.get_text_features(**inputs).pooler_output
            return EmbedResponse(vec=_coerce_512(text_embeds.squeeze().cpu().numpy()))
        except Exception as exc:
            raise _model_error(cfg, "inference", 500, exc) from exc

    @app.post("/detect/voice", response_model=VoiceDetectResponse)
    def detect_voice(req: VoiceDetectRequest) -> VoiceDetectResponse:
        samples = _decode_voice_chunk(req.audio_b64)
        try:
            vad, features, events, rule = _load_voice_models(cfg)
        except Exception as exc:
            raise _voice_error("load", 503, exc) from exc
        if not len(samples):
            return classify_voice([], [], 0.0, rule.rule)

        torch = import_module("torch")
        np = import_module("numpy")

        try:
            with torch.no_grad():
                with _VAD_LOCK:
                    windows = vad.audio_forward(
                        torch.from_numpy(samples.astype(np.float32) / 32768.0),
                        sr=VOICE_SAMPLE_RATE,
                    )
                feat, _ = features.extract(samples)
                if feat.shape[0]:
                    frames, _ = events.forward(feat.unsqueeze(0))
                    event_probabilities = frames.squeeze(0).numpy()
                else:
                    event_probabilities = []
            return classify_voice(
                windows.reshape(-1).numpy(),
                event_probabilities,
                len(samples) / VOICE_SAMPLE_RATE,
                rule.rule,
            )
        except Exception as exc:
            raise _voice_error("inference", 500, exc) from exc

    @app.get("/detect/voice/rule", response_model=VoiceRuleResponse)
    def detect_voice_rule() -> VoiceRuleResponse:
        try:
            return _load_voice_models(cfg)[3]
        except Exception as exc:
            raise _voice_error("load", 503, exc) from exc

    return app


# Default-config app for in-process consumers (tests import ``app`` and
# patch ``_MODEL``/``_PROCESSOR``). The deployed entrypoint is ``main()``,
# which parses the container env once and builds its own app from it.
app = build_app(ClapEmbedConfig())


def main() -> None:
    """Deployed entrypoint. The container contract (Dockerfile ENV +
    Helm values) configures the sidecar via environment — parsed here,
    once, and nowhere else. Defaults are single-sourced from the
    dataclass."""
    uvicorn = import_module("uvicorn")

    defaults = ClapEmbedConfig()
    cfg = ClapEmbedConfig(
        model_name=os.environ.get("CLAP_EMBED_MODEL", defaults.model_name),
        model_revision=os.environ.get(
            "CLAP_EMBED_MODEL_REVISION",
            defaults.model_revision,
        ),
        sample_rate=int(
            os.environ.get("CLAP_EMBED_SAMPLE_RATE", str(defaults.sample_rate))
        ),
        device=os.environ.get("CLAP_EMBED_DEVICE", defaults.device),
        host=os.environ.get("HOST", defaults.host),
        port=int(os.environ.get("PORT", str(defaults.port))),
        voice_event_model_dir=os.environ.get(
            "CLAP_EMBED_VOICE_EVENT_MODEL_DIR", defaults.voice_event_model_dir
        ),
    )
    uvicorn.run(build_app(cfg), host=cfg.host, port=cfg.port, log_level="info")


if __name__ == "__main__":
    main()
