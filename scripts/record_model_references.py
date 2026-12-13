#!/usr/bin/env python3
"""Record the reference model outputs the parity tests compare served models to.

Tests never load a model in-process (tests/fixtures/no_local_models.py refuses
it). The parity tests instead compare what the cluster serves against outputs
recorded here, once, from each model's own reference library at the pinned
revision, on CPU:

- ``lateon.json``: per-token matrices from ``pylate.models.ColBERT`` for
  ``lightonai/LateOn`` (``colbert_pylate``), query and document side;
- ``denseon.json``: the normalized ``sentence_transformers`` vector for
  ``lightonai/DenseOn`` (``denseon``) of a ``document: `` prompted text;
- ``face_embed.json``: InsightFace ``FaceAnalysis`` faces (box, normalized
  ArcFace vector, detection score) for the frames in
  ``tests/fixtures/model_references/face_embed/``, from the full Buffalo_L
  pack with ONNX Runtime's default sessions. InsightFace is not a project
  dependency; record it inside the face-embed image:

    docker run --rm -u "$(id -u)" -v "$PWD:/repo" -w /repo \
        cogniverse/face-embed:<tag> python scripts/record_model_references.py face_embed

- ``voice_detection.json``: for stretches of the clips in
  ``tests/fixtures/model_references/voice_detection/`` (16 kHz mono audio cut
  from the tracked sample videos), how many Silero VAD windows are voiced and
  clear and how many FireRedVAD audio event frames carry speech or singing.
  Neither library is a project dependency; record it inside the clap-embed
  image, which also holds the event model:

    docker run --rm -u "$(id -u)" -v "$PWD:/repo" -w /repo \
        cogniverse/clap-embed:<tag> python scripts/record_model_references.py voice_detection

- ``gliclass.json`` and ``gliclass_adapter/``: label probabilities from
  ``ClassifierFinetuner.predict`` (the router trainer's scoring path) for
  ``knowledgator/gliclass-v4-edge`` (``gliclass``) over eight router queries,
  from the base model and with a small LoRA adapter (rank 2 on every
  ``query_proj``, randomly initialized from a fixed seed) saved beside it, so
  the served sidecar is compared with and without an adapter;
- ``embeddinggemma2.json``: normalized ``sentence_transformers`` vectors for
  ``google/embeddinggemma-2`` (``vllm_omni_embed``) of the first six golden
  retrieval queries with the query prompt, and of a 10 s audio window and a
  6 s video chunk of a corpus clip, cut with the ffmpeg arguments ingestion
  uses and embedded without a prefix. The model needs transformers 5.19
  and sentence-transformers 6.1, newer than the workspace pins, so record it
  in an isolated environment:

    uv run --isolated --no-project --with sentence-transformers==6.1.0 \
        --with transformers==5.19.0 --with torch --with torchvision \
        --with torchcodec --with numpy --with pillow --with librosa --with av \
        --index https://download.pytorch.org/whl/cpu \
        --index-strategy unsafe-best-match \
        python scripts/record_model_references.py embeddinggemma2

- ``pplx_embed.json``: mean-pooled float vectors from the model's own
  ``transformers`` code for ``perplexity-ai/pplx-embed-v1-0.6b``
  (``pplx_embed``), with their 8-bit form ``round(tanh(x) * 127)``, for four
  document texts and two queries, no prompt on either. The model's code needs
  a newer ``transformers`` than the workspace pins; record it inside the vLLM
  image, which carries one, with the model in the host's cache:

    docker run --rm -u "$(id -u)" --network none -v "$PWD:/repo" -w /repo \
        -v "$HOME/.cache/huggingface:/hf:ro" -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 \
        -e HF_MODULES_CACHE=/tmp/hf_modules --entrypoint python3 \
        vllm/vllm-openai-rocm:<tag> scripts/record_model_references.py pplx_embed

Each file records the model, revision, library versions, device and inputs
beside the outputs. Regenerate after a pinned revision changes:

    uv run python scripts/record_model_references.py lateon denseon gliclass
"""

from __future__ import annotations

import os

# Hide every accelerator before torch is imported, so the models load on CPU.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""

import json  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from importlib.metadata import version  # noqa: E402
from pathlib import Path  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "tests" / "fixtures" / "model_references"

LATEON_CASES = (
    ("what is a vector database", True),
    ("Vespa stores token embeddings as tensor<bfloat16>(token{}, v[128]).", False),
)
GLICLASS_QUERIES = (
    "man lifting",
    "What is the man wearing in the video?",
    "a yellow t",
    "people shoveling",
    "dog barking in the distance",
    "quarterly revenue table in the 10-K",
    "a red car parked on the street",
    "Can you describe what happens in the video?",
)
GLICLASS_ADAPTER_SEED = 13
DENSEON_TEXTS = ("Vespa is a vector database for low-latency retrieval.",)
DENSEON_PROMPT = "document: "
PPLX_CASES = (
    ("Who operates the nodes in the Tor network?", True),
    ("glacier survey findings", True),
    ("The ferry docks at the pier every morning at seven.", False),
    (
        "Quarterly revenue rose 12% as cloud subscriptions grew faster than "
        "hardware sales, while operating margin narrowed to 18%.",
        False,
    ),
    ("Die Fähre legt jeden Morgen um sieben Uhr am Pier an.", False),
    (
        "Section 4.2 describes how the turbine blades are inspected for cracks "
        "after every 500 operating hours, using dye penetrant testing on the "
        "leading edge and an ultrasonic scan of the root.",
        False,
    ),
)


def _spec(service: str):
    # Loaded by path: the module is stdlib-only, while the package's __init__
    # needs the workspace's dependencies, which an isolated recording
    # environment does not install.
    import importlib.util

    path = REPO_ROOT / "libs/foundation/cogniverse_foundation/inference_specs.py"
    module_spec = importlib.util.spec_from_file_location("inference_specs", path)
    module = importlib.util.module_from_spec(module_spec)
    sys.modules["inference_specs"] = module
    module_spec.loader.exec_module(module)
    return module.get_inference_service_spec(service)


def _require_cpu(model) -> str:
    import torch

    if torch.cuda.is_available():
        raise SystemExit("an accelerator is visible; references are recorded on CPU")
    devices = {parameter.device.type for parameter in model.parameters()}
    if devices != {"cpu"}:
        raise SystemExit(f"model parameters are on {sorted(devices)}, not cpu")
    return "cpu"


def _write(name: str, payload: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / name
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(REPO_ROOT)}")


def record_lateon() -> None:
    import numpy as np
    import pylate.models as pylate_models

    spec = _spec("colbert_pylate")
    model = pylate_models.ColBERT(
        spec.model_id, device="cpu", revision=spec.model_revision
    )
    device = _require_cpu(model)
    cases = []
    for text, is_query in LATEON_CASES:
        matrix = np.asarray(
            model.encode([text], is_query=is_query)[0], dtype=np.float32
        )
        cases.append({"text": text, "is_query": is_query, "embedding": matrix.tolist()})
    _write(
        "lateon.json",
        {
            "service": spec.name,
            "model": spec.model_id,
            "revision": spec.model_revision,
            "library": {"pylate": version("pylate"), "torch": version("torch")},
            "device": device,
            "recorded_by": "scripts/record_model_references.py",
            "cases": cases,
        },
    )


def record_denseon() -> None:
    import numpy as np
    import sentence_transformers

    spec = _spec("denseon")
    model = sentence_transformers.SentenceTransformer(
        spec.model_id, device="cpu", revision=spec.model_revision
    )
    device = _require_cpu(model)
    cases = []
    for text in DENSEON_TEXTS:
        vector = np.asarray(
            model.encode([f"{DENSEON_PROMPT}{text}"], normalize_embeddings=True)[0],
            dtype=np.float32,
        )
        cases.append({"text": text, "is_query": False, "embedding": vector.tolist()})
    _write(
        "denseon.json",
        {
            "service": spec.name,
            "model": spec.model_id,
            "revision": spec.model_revision,
            "library": {
                "sentence_transformers": version("sentence-transformers"),
                "torch": version("torch"),
            },
            "device": device,
            "prompt": DENSEON_PROMPT,
            "normalized": True,
            "recorded_by": "scripts/record_model_references.py",
            "cases": cases,
        },
    )


OMNI_QUERY_PROMPT = "task: search result | query: "
GOLDEN_QUERIES = (
    REPO_ROOT / "data/testset/evaluation/sample_videos_retrieval_queries.json"
)
OMNI_MEDIA_SOURCE = "data/testset/evaluation/sample_videos/v_-IMXSEIabMM.mp4"
# (media, start s, end s, ffmpeg output arguments): the arguments
# _extract_audio_wav_b64 and _extract_segment_b64 cut with.
OMNI_MEDIA_CASES = (
    ("audio", 0.0, 10.0, ["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"]),
    (
        "video",
        0.0,
        6.0,
        [
            "-an",
            "-vf",
            "select='isnan(prev_selected_t)"
            "+gt(floor(t*1),floor(prev_selected_t*1))',"
            "setpts=N/(1*TB),fps=1",
            "-c:v",
            "libx264",
        ],
    ),
)


def _omni_media_case(model, tmp_dir: Path, media, start, end, ffmpeg_args) -> dict:
    import subprocess

    import numpy as np

    cut = tmp_dir / f"{media}.{'wav' if media == 'audio' else 'mp4'}"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            str(start),
            "-t",
            str(end - start),
            "-i",
            str(REPO_ROOT / OMNI_MEDIA_SOURCE),
            *ffmpeg_args,
            "-y",
            str(cut),
        ],
        check=True,
    )
    vector = np.asarray(
        model.encode({media: str(cut)}, normalize_embeddings=True), dtype=np.float32
    )
    return {
        "media": media,
        "source": OMNI_MEDIA_SOURCE,
        "start": start,
        "end": end,
        "embedding": vector.tolist(),
    }


def record_embeddinggemma2() -> None:
    import numpy as np
    import sentence_transformers

    spec = _spec("vllm_omni_embed")
    model = sentence_transformers.SentenceTransformer(
        spec.model_id, device="cpu", revision=spec.model_revision
    )
    device = _require_cpu(model)
    queries = [row["query"] for row in json.loads(GOLDEN_QUERIES.read_text())[:6]]
    cases = []
    for text in queries:
        vector = np.asarray(
            model.encode([text], prompt=OMNI_QUERY_PROMPT, normalize_embeddings=True)[
                0
            ],
            dtype=np.float32,
        )
        cases.append({"text": text, "is_query": True, "embedding": vector.tolist()})
    with tempfile.TemporaryDirectory() as tmp_dir:
        media_cases = [
            _omni_media_case(model, Path(tmp_dir), *case) for case in OMNI_MEDIA_CASES
        ]
    _write(
        "embeddinggemma2.json",
        {
            "service": spec.name,
            "model": spec.model_id,
            "revision": spec.model_revision,
            "library": {
                "sentence_transformers": version("sentence-transformers"),
                "transformers": version("transformers"),
                "torch": version("torch"),
            },
            "device": device,
            "prompt": OMNI_QUERY_PROMPT,
            "normalized": True,
            "recorded_by": "scripts/record_model_references.py",
            "cases": cases,
            "media_cases": media_cases,
        },
    )


FACE_FRAMES_DIR = OUTPUT_DIR / "face_embed"


def record_face_embed() -> None:
    import cv2
    import insightface
    import onnxruntime
    from insightface.app import FaceAnalysis

    sys.path.insert(
        0, str(REPO_ROOT / "libs/cli/cogniverse_cli/modal_inference/servers")
    )
    from face import FACE_MODEL_NAME, FACE_MODEL_REVISION  # noqa: PLC0415

    model_root = os.environ.get("FACE_EMBED_MODEL_ROOT", "/opt/insightface")
    app = FaceAnalysis(name=FACE_MODEL_NAME, root=model_root)
    app.prepare(ctx_id=-1, det_size=(640, 640))
    cases = []
    for frame in sorted(FACE_FRAMES_DIR.glob("*.jpg")):
        faces = sorted(app.get(cv2.imread(str(frame))), key=lambda f: tuple(f.bbox))
        cases.append(
            {
                "frame": frame.name,
                "faces": [
                    {
                        "bbox": [int(c) for c in face.bbox.astype(int).tolist()],
                        "vec": [float(v) for v in face.normed_embedding.tolist()],
                        "det_score": float(face.det_score),
                    }
                    for face in faces
                ],
            }
        )
    _write(
        "face_embed.json",
        {
            "service": "face_embed",
            "model": FACE_MODEL_NAME,
            "revision": FACE_MODEL_REVISION,
            "library": {
                "insightface": insightface.__version__,
                "onnxruntime": onnxruntime.__version__,
            },
            "device": "cpu",
            "recorded_by": "scripts/record_model_references.py",
            "cases": cases,
        },
    )


def record_gliclass() -> None:
    import shutil

    import torch
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model

    from cogniverse_core.common.router_vocabulary import (
        ROUTER_CRITERIA,
        ROUTER_INSTRUCTION,
        ROUTER_QUERY_PREFIX,
    )
    from cogniverse_finetuning.training.classifier_trainer import (
        ClassifierFinetuner,
        RouterLabels,
    )

    spec = _spec("gliclass")
    base = snapshot_download(
        spec.model_id,
        revision=spec.model_revision,
        allow_patterns=["*.json", "model.safetensors"],
    )
    labels = RouterLabels(
        instruction=ROUTER_INSTRUCTION, criteria=dict(ROUTER_CRITERIA)
    )
    model = ClassifierFinetuner.load(base, None)
    device = _require_cpu(model)
    torch.manual_seed(GLICLASS_ADAPTER_SEED)
    adapter = get_peft_model(
        model,
        LoraConfig(
            r=2, lora_alpha=16, target_modules=["query_proj"], init_lora_weights=False
        ),
    )
    adapter.peft_config["default"].base_model_name_or_path = spec.model_id
    adapter_dir = OUTPUT_DIR / "gliclass_adapter"
    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)
    adapter.save_pretrained(adapter_dir)
    (adapter_dir / "README.md").unlink()
    _write(
        "gliclass.json",
        {
            "service": spec.name,
            "model": spec.model_id,
            "revision": spec.model_revision,
            "library": {
                name: version(name)
                for name in ("gliclass", "peft", "torch", "transformers")
            },
            "device": device,
            "recorded_by": "scripts/record_model_references.py",
            "instruction": labels.instruction,
            "labels": labels.criteria,
            "texts": [f"{ROUTER_QUERY_PREFIX}{query}" for query in GLICLASS_QUERIES],
            "adapter_dir": str(adapter_dir.relative_to(REPO_ROOT)),
            "base": ClassifierFinetuner.predict(base, None, GLICLASS_QUERIES, labels),
            "adapter": ClassifierFinetuner.predict(
                base, str(adapter_dir), GLICLASS_QUERIES, labels
            ),
        },
    )


VOICE_CLIPS_DIR = OUTPUT_DIR / "voice_detection"
# (clip, first sample, one past the last sample).
VOICE_CASES = (
    ("v_-D1gdv_gQyw_first_6s.flac", 0, 96000),
    ("v_-D1gdv_gQyw_first_6s.flac", 0, 32000),
    ("v_-6dz6tBH77I.flac", 0, 128917),
    ("v_-6dz6tBH77I.flac", 48000, 80000),
)


def record_voice_detection() -> None:
    import argparse
    import hashlib

    import numpy as np
    import soundfile as sf
    import torch
    from fireredvad.core.audio_feat import AudioFeat
    from fireredvad.core.detect_model import DetectModel
    from silero_vad import load_silero_vad

    model_dir = Path(
        os.environ.get("CLAP_EMBED_VOICE_EVENT_MODEL_DIR", "/opt/voice-events")
    )
    with torch.serialization.safe_globals([argparse.Namespace]):
        package = torch.load(
            model_dir / "model.pth.tar", map_location="cpu", weights_only=True
        )
    events = DetectModel(package["args"])
    events.load_state_dict(package["model_state_dict"], strict=True)
    events.eval()
    _require_cpu(events)
    features = AudioFeat(str(model_dir / "cmvn.ark"))
    vad = load_silero_vad()

    def averaged(track):
        return np.convolve(track, np.ones(5) / 5, mode="same")

    cases = []
    for clip, start, end in VOICE_CASES:
        clip_bytes = (VOICE_CLIPS_DIR / clip).read_bytes()
        samples, rate = sf.read(VOICE_CLIPS_DIR / clip, dtype="int16")
        if rate != 16000 or samples.ndim != 1:
            raise SystemExit(f"{clip}: expected 16 kHz mono, got {rate} Hz")
        samples = samples[start:end]
        if len(samples) != end - start:
            raise SystemExit(f"{clip}: holds no samples {start}-{end}")
        with torch.no_grad():
            windows = (
                vad.audio_forward(
                    torch.from_numpy(samples.astype(np.float32) / 32768.0), sr=16000
                )
                .reshape(-1)
                .numpy()
            )
            feat, _ = features.extract(samples)
            frames = events.forward(feat.unsqueeze(0))[0].squeeze(0).numpy()
        cases.append(
            {
                "clip": clip,
                "clip_sha256": hashlib.sha256(clip_bytes).hexdigest(),
                "start_sample": start,
                "end_sample": end,
                "vad_windows": int(len(windows)),
                "voiced_windows": int((windows >= 0.5).sum()),
                "clear_windows": int((windows >= 0.8).sum()),
                "event_frames": int(len(frames)),
                "speech_or_singing_frames": int(
                    (
                        (averaged(frames[:, 0]) >= 0.4)
                        | (averaged(frames[:, 1]) >= 0.5)
                    ).sum()
                ),
            }
        )
    _write(
        "voice_detection.json",
        {
            "service": "clap_embed",
            "event_model_sha256": {
                name: hashlib.sha256((model_dir / name).read_bytes()).hexdigest()
                for name in ("model.pth.tar", "cmvn.ark")
            },
            "library": {
                "silero-vad": version("silero-vad"),
                "fireredvad": version("fireredvad"),
                "kaldi-native-fbank": version("kaldi-native-fbank"),
                "kaldiio": version("kaldiio"),
                "torch": torch.__version__,
                "numpy": np.__version__,
            },
            "device": "cpu",
            "recorded_by": "scripts/record_model_references.py",
            "cases": cases,
        },
    )


def record_pplx_embed() -> None:
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    spec = _spec("pplx_embed")
    tokenizer = AutoTokenizer.from_pretrained(
        spec.model_id, revision=spec.model_revision, trust_remote_code=True
    )
    model = AutoModel.from_pretrained(
        spec.model_id, revision=spec.model_revision, trust_remote_code=True
    ).eval()
    device = _require_cpu(model)
    cases = []
    with torch.no_grad():
        for text, is_query in PPLX_CASES:
            batch = tokenizer([text], return_tensors="pt")
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            vector = ((hidden * mask).sum(1) / mask.sum(1))[0].numpy()
            vector = vector.astype(np.float32)
            cases.append(
                {
                    "text": text,
                    "is_query": is_query,
                    "embedding": vector.tolist(),
                    "int8": np.round(np.tanh(vector) * 127).astype(int).tolist(),
                }
            )
    _write(
        "pplx_embed.json",
        {
            "service": spec.name,
            "model": spec.model_id,
            "revision": spec.model_revision,
            "library": {
                "transformers": version("transformers"),
                "torch": version("torch"),
            },
            "device": device,
            "prompt": "",
            "pooling": "mean",
            "recorded_by": "scripts/record_model_references.py",
            "cases": cases,
        },
    )


RECORDERS = {
    "lateon": record_lateon,
    "gliclass": record_gliclass,
    "denseon": record_denseon,
    "face_embed": record_face_embed,
    "embeddinggemma2": record_embeddinggemma2,
    "pplx_embed": record_pplx_embed,
    "voice_detection": record_voice_detection,
}


def main() -> None:
    for name in sys.argv[1:] or ("lateon", "denseon"):
        RECORDERS[name]()


if __name__ == "__main__":
    main()
