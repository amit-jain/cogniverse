"""Authenticated scale-to-zero Modal App for pinned CLAP embeddings and
voice detection."""

import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import modal

from cogniverse_foundation.inference_specs import get_inference_service_spec

_SPEC = get_inference_service_spec("clap_embed")
_CACHE_PATH = "/root/.cache/huggingface"
# FireRedVAD's audio event model at a pinned revision, file name -> SHA256.
_VOICE_EVENT_MODEL_URL = (
    "https://huggingface.co/FireRedTeam/FireRedVAD/resolve/"
    "7990aaccc6b7aec1e527743bd30201f2c4a03b8c/AED"
)
_VOICE_EVENT_MODEL_FILES = {
    "model.pth.tar": "ad08a4e05b58ca328154e158d24cff57a2fe796ceabb63bb701544c3f7d4f7ad",
    "cmvn.ark": "c87f6f13edf0f0ec7535ddfc9cc3387d9268cb234b70182d566c5e2edf3ca473",
}
_VOICE_EVENT_MODEL_DIR = "/opt/voice-events"


def _install_voice_event_model(
    *, url: str, files: dict[str, str], model_dir: str
) -> None:
    """Download, verify, and atomically install the voice event model."""

    target = Path(model_dir)
    if target.exists():
        raise FileExistsError(f"voice event model already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(prefix=f".{target.name}-", dir=str(target.parent))
    )
    try:
        for filename, expected_sha256 in files.items():
            digest = hashlib.sha256()
            with (
                urlopen(f"{url}/{filename}") as response,
                (staging_dir / filename).open("wb") as destination,
            ):
                while chunk := response.read(1024 * 1024):
                    digest.update(chunk)
                    destination.write(chunk)
            actual_sha256 = digest.hexdigest()
            if actual_sha256 != expected_sha256:
                raise RuntimeError(
                    f"{filename} SHA256 mismatch: "
                    f"expected {expected_sha256}, got {actual_sha256}"
                )
        staging_dir.rename(target)
    except BaseException as install_error:
        try:
            shutil.rmtree(staging_dir)
        except BaseException as cleanup_error:
            install_error.add_note(
                f"failed to remove voice event model staging directory "
                f"{staging_dir} ({type(cleanup_error).__name__}): {cleanup_error}"
            )
        raise


def _build_image():
    return (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("ca-certificates", "libgomp1", "libsndfile1")
        .pip_install(
            "fastapi==0.135.3",
            "fireredvad==0.0.2",
            "kaldi-native-fbank==1.23.3",
            "kaldiio==2.18.1",
            "librosa==0.11.0",
            "numpy==1.26.4",
            "pydantic==2.13.0",
            "silero-vad==6.3",
            "soundfile==0.13.1",
            "textgrid==1.6.1",
            "torch==2.8.0",
            "transformers==5.3.0",
            extra_index_url="https://download.pytorch.org/whl/cu128",
        )
        .env(
            {
                "CLAP_EMBED_DEVICE": "cuda",
                "CLAP_EMBED_MODEL": _SPEC.model_id,
                "CLAP_EMBED_MODEL_REVISION": _SPEC.model_revision,
                "HF_HOME": _CACHE_PATH,
            }
        )
        .run_function(
            _install_voice_event_model,
            kwargs={
                "url": _VOICE_EVENT_MODEL_URL,
                "files": _VOICE_EVENT_MODEL_FILES,
                "model_dir": _VOICE_EVENT_MODEL_DIR,
            },
        )
        .add_local_python_source(
            "cogniverse_cli.modal_inference",
            "cogniverse_foundation.inference_specs",
            copy=True,
        )
    )


_image = _build_image()
_volume = modal.Volume.from_name(
    "cogniverse-huggingface-cache",
    create_if_missing=True,
)
_secrets = [
    modal.Secret.from_name(
        "cogniverse-inference-api-key",
        required_keys=["COGNIVERSE_INFERENCE_API_KEY"],
    )
]

app = modal.App(_SPEC.modal_app)


@app.function(
    image=_image,
    gpu=list(_SPEC.gpu_candidates),
    volumes={_CACHE_PATH: _volume},
    secrets=_secrets,
    min_containers=_SPEC.min_containers,
    scaledown_window=_SPEC.scaledown_window,
    timeout=900,
    startup_timeout=900,
    serialized=True,
    name=_SPEC.modal_object,
)
@modal.concurrent(max_inputs=32)
@modal.asgi_app()
def inference():
    from cogniverse_cli.modal_inference.servers.clap import (
        ClapEmbedConfig,
        build_app,
    )
    from cogniverse_cli.modal_inference.serving import build_authenticated_asgi_app

    production_app = build_app(
        ClapEmbedConfig(
            model_name=_SPEC.model_id,
            model_revision=_SPEC.model_revision,
            device="cuda",
            voice_event_model_dir=_VOICE_EVENT_MODEL_DIR,
        )
    )
    return build_authenticated_asgi_app(
        production_app,
        model_id=_SPEC.model_id,
        model_revision=_SPEC.model_revision,
    )
