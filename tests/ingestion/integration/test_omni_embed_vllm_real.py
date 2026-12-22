"""Real ``vllm_omni_embed`` (EmbeddingGemma 2 on vLLM): the serving contract.

Resolves the cluster's service and pins what the production client relies on:

- the server samples video at 1 fps: a full-rate 6 s clip costs exactly
  twice a 3 s one, and the client's one-frame-per-second cut of each span
  costs the same;
- every content part the client sends is accepted and lands in one space with
  the query text: a chunk of a snow-shoveling news clip is nearer to a query
  about snow shoveling than to an unrelated one, for each modality;
- a chunk of a video without an audio stream, embedded from its frames alone,
  ranks among chunks embedded with their audio;
- production query vectors, and the bare audio window and video chunk
  documents ingestion sends, match the Sentence-Transformers reference
  recorded on CPU by ``scripts/record_model_references.py`` (cosine >= 0.99);
- the server reads at most 32 frames of a video and drops the rest without
  an error;
- a request past the 8192-token context surfaces the server's 400.
"""

from __future__ import annotations

import base64
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import requests

from cogniverse_core.common.models.model_loaders import (
    OMNI_MAX_VIDEO_FRAMES,
    ModelLoaderFactory,
    RemoteInferenceClient,
    _extract_segment_b64,
)
from cogniverse_core.query.encoders import EmbeddingGemma2QueryEncoder
from tests.utils.model_references import (
    load_reference,
    reference_embedding,
    reference_media_embedding,
)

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

MODEL = "google/embeddinggemma-2"
SNOW_CLIP = Path("data/testset/evaluation/sample_videos/v_-IMXSEIabMM.mp4")
BUNNY_CLIP = Path("data/testset/evaluation/sample_videos/big_buck_bunny_clip.mp4")
NEAR = "people shoveling snow after a snowstorm"
FAR = "a dog catching a frisbee on a sunny beach"


@pytest.fixture(scope="module")
def omni_url(remote_inference):
    return remote_inference.resolve("vllm_omni_embed").base_url


def _wrapper(url: str, modalities: list[str]):
    loader = ModelLoaderFactory.create_loader(
        MODEL,
        {
            "model_loader": "embeddinggemma2",
            "remote_inference_url": url,
            "modalities": modalities,
        },
    )
    return loader.load_model()[0]


def _prompt_tokens(url: str, content: list[dict]) -> int:
    response = requests.post(
        f"{url}/v1/embeddings",
        json={"model": MODEL, "messages": [{"role": "user", "content": content}]},
        timeout=600,
    )
    assert response.status_code == 200, response.text[:500]
    return response.json()["usage"]["prompt_tokens"]


def test_the_service_serves_the_pinned_model(omni_url):
    response = requests.get(f"{omni_url}/v1/models", timeout=30)

    assert response.status_code == 200
    assert [model["id"] for model in response.json()["data"]] == [MODEL]


def _full_rate_b64(seconds: float, into: Path) -> str:
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-t",
            str(seconds),
            "-i",
            str(SNOW_CLIP),
            "-an",
            "-c:v",
            "libx264",
            "-y",
            str(into),
        ],
        capture_output=True,
        check=True,
    )
    return base64.b64encode(into.read_bytes()).decode()


def test_video_is_sampled_at_one_frame_per_second(omni_url, tmp_path):
    prompt = [{"type": "text", "text": "snow"}]

    def video_tokens(b64: str) -> int:
        video = {
            "type": "video_url",
            "video_url": {"url": "data:video/mp4;base64," + b64},
        }
        return _prompt_tokens(omni_url, [*prompt, video]) - _prompt_tokens(
            omni_url, prompt
        )

    # A fixed frame count would cost the same for both spans; one frame per
    # second makes the 6 s clip exactly twice the 3 s one. Each frame of
    # this 320x240 clip is 120 soft tokens plus its begin and end tokens.
    assert (
        video_tokens(_full_rate_b64(3.0, tmp_path / "three.mp4")),
        video_tokens(_full_rate_b64(6.0, tmp_path / "six.mp4")),
        video_tokens(_extract_segment_b64(SNOW_CLIP, 0.0, 3.0)),
        video_tokens(_extract_segment_b64(SNOW_CLIP, 0.0, 6.0)),
    ) == (3 * 122, 6 * 122, 3 * 122, 6 * 122)


def test_frames_past_the_cap_are_dropped_without_an_error(omni_url):
    prompt = [{"type": "text", "text": "snow"}]

    def frames(seconds: float) -> float:
        video = {
            "type": "video_url",
            "video_url": {
                "url": "data:video/mp4;base64,"
                + _extract_segment_b64(SNOW_CLIP, 0.0, seconds)
            },
        }
        tokens = _prompt_tokens(omni_url, [*prompt, video]) - _prompt_tokens(
            omni_url, prompt
        )
        return tokens / 122

    # The profile validator holds a chunk to this many seconds for this reason.
    assert (frames(31.0), frames(32.0), frames(33.0), frames(45.0)) == (
        31,
        OMNI_MAX_VIDEO_FRAMES,
        OMNI_MAX_VIDEO_FRAMES,
        OMNI_MAX_VIDEO_FRAMES,
    )


@pytest.mark.parametrize(
    "modalities", (["video", "audio"], ["video"], ["audio"]), ids="+".join
)
def test_each_modality_lands_in_the_query_space(omni_url, modalities):
    wrapper = _wrapper(omni_url, modalities)
    if modalities == ["audio"]:
        chunk = wrapper.embed_audio_window(SNOW_CLIP, 0.0, 10.0)
    else:
        chunk = wrapper.process_video_segment(SNOW_CLIP, 0.0, 6.0)["embeddings_np"]
    near, far = wrapper.embed_text(NEAR), wrapper.embed_text(FAR)

    assert chunk.shape == (768,)
    assert float(np.linalg.norm(chunk)) == pytest.approx(1.0, abs=1e-5)
    assert float(chunk @ near) > float(chunk @ far)


def test_a_chunk_without_audio_ranks_among_chunks_with_audio(omni_url, tmp_path):
    clips = Path("tests/system/resources/videos")
    knife, discus = clips / "v_-D1gdv_gQyw.mp4", clips / "v_-6dz6tBH77I.mp4"
    both, frames = _wrapper(omni_url, ["video", "audio"]), _wrapper(omni_url, ["video"])

    def without_audio(source: Path) -> Path:
        into = tmp_path / source.name
        subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(source), "-map", "0:v:0"]
            + ["-c", "copy", str(into)],
            check=True,
        )
        return into

    def chunk(wrapper, video: Path) -> np.ndarray:
        return wrapper.process_video_segment(video, 0.0, 6.0)["embeddings_np"]

    chunks = {
        "knife": chunk(both, knife),
        "silent knife": chunk(both, without_audio(knife)),
        "discus": chunk(both, discus),
        "silent discus": chunk(both, without_audio(discus)),
    }

    def ranked(query: str) -> list[str]:
        vector = both.embed_text(query)
        return sorted(chunks, key=lambda name: -float(chunks[name] @ vector))

    assert [
        round(float(chunks[f"silent {name}"] @ chunk(frames, video)), 4)
        for name, video in (("knife", knife), ("discus", discus))
    ] == [1.0, 1.0]
    assert ranked("an athlete throwing a discus from a net cage") == [
        "discus",
        "silent discus",
        "knife",
        "silent knife",
    ]
    assert ranked("a man striking sparks with a knife to light a fire outdoors") == [
        "knife",
        "silent knife",
        "discus",
        "silent discus",
    ]


def _frame(video: Path, at: float, out: Path) -> Path:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{at}", "-i", str(video)]
        + ["-frames:v", "1", "-q:v", "3", "-y", str(out)],
        check=True,
    )
    return out


def test_a_query_photo_lands_on_its_stored_photo(omni_url, tmp_path):
    from PIL import Image

    snow = _frame(SNOW_CLIP, 2.0, tmp_path / "snow.jpg")
    bunny = _frame(BUNNY_CLIP, 30.0, tmp_path / "bunny.jpg")
    stored = _wrapper(omni_url, ["image"])
    stored_snow, stored_bunny = stored.embed_image(snow), stored.embed_image(bunny)

    query = EmbeddingGemma2QueryEncoder(omni_url).encode_image(Image.open(snow))

    assert query.shape == (768,)
    # The query photo is re-sent as PNG, so it matches its stored JPEG to
    # within the re-encoding.
    assert round(float(query @ stored_snow), 4) >= 0.99
    assert float(query @ stored_snow) > float(query @ stored_bunny)
    near = EmbeddingGemma2QueryEncoder(omni_url).encode(NEAR)
    assert float(near @ stored_snow) > float(near @ stored_bunny)


def test_query_vectors_match_the_sentence_transformers_reference(omni_url):
    reference = load_reference("embeddinggemma2")
    assert (reference["model"], reference["prompt"], reference["device"]) == (
        MODEL,
        "task: search result | query: ",
        "cpu",
    )
    encoder = EmbeddingGemma2QueryEncoder(omni_url)

    def cosine(text: str) -> float:
        # The bf16 reference is normalized to within 0.4 %, so renormalize.
        expected = reference_embedding(reference, text, is_query=True)
        return round(
            float(encoder.encode(text) @ (expected / np.linalg.norm(expected))), 4
        )

    cosines = {case["text"]: cosine(case["text"]) for case in reference["cases"]}

    assert len(cosines) == 6
    assert {text: cosine >= 0.99 for text, cosine in cosines.items()} == {
        text: True for text in cosines
    }, cosines


@pytest.mark.parametrize("media", ("audio", "video"))
def test_media_documents_match_the_sentence_transformers_reference(omni_url, media):
    reference = load_reference("embeddinggemma2")
    case, expected = reference_media_embedding(reference, media)
    source = Path(case["source"])
    assert source == SNOW_CLIP
    wrapper = _wrapper(omni_url, [media])
    if media == "audio":
        served = wrapper.embed_audio_window(source, case["start"], case["end"])
    else:
        served = wrapper.process_video_segment(source, case["start"], case["end"])[
            "embeddings_np"
        ]

    # A task prefix on the media moves the vector to cosine 0.93-0.99.
    assert round(float(served @ (expected / np.linalg.norm(expected))), 4) >= 0.999


def test_a_request_past_the_context_is_refused_with_the_server_reason(omni_url):
    client = RemoteInferenceClient(omni_url)

    with pytest.raises(ValueError) as caught:
        client.embed_messages([{"type": "text", "text": "snow " * 9000}], timeout=120.0)

    assert str(caught.value).startswith(
        f"vllm_omni_embed at {omni_url} rejected the request (400): "
    )
