"""The pplx page sidecar's request contract, without its model.

A scripted model stands in for the checkpoint; the served model's own
vectors are tested against the cluster's pod in
``tests/ingestion/integration/test_document_pplx_page_profile.py``.
"""

from __future__ import annotations

import base64
import io
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from cogniverse_cli.modal_inference.servers import pplx_page as server
from fastapi.testclient import TestClient
from PIL import Image

from cogniverse_core.common.models.model_loaders import PPLX_PAGE_BAND_COUNTS
from cogniverse_foundation.inference_specs import get_inference_service_spec


def _png(width: int = 12, height: int = 16, colour=(200, 10, 10)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(buffer, "PNG")
    return buffer.getvalue()


def _url(data: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def _page_body(url: str | None = None, **extra) -> dict:
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": url or _url(_png())}}
                ],
            }
        ],
        "bands": 8,
        **extra,
    }


def _vector(leading: list[int]) -> np.ndarray:
    vector = np.zeros(server.DIMENSION, dtype=np.int8)
    vector[: len(leading)] = leading
    return vector


class _ScriptedModel:
    """Answers as the checkpoint's own ``encode_queries`` / ``encode_images``
    do: a list holding one array of row vectors per query or page."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.inside = 0
        self.most_inside = 0
        self.entered = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self._count = threading.Lock()

    def _forward(self):
        with self._count:
            self.inside += 1
            self.most_inside = max(self.most_inside, self.inside)
        self.entered.set()
        self.release.wait(30)
        with self._count:
            self.inside -= 1

    def encode_queries(self, queries, batch_size):
        self.calls.append(("queries", queries, batch_size))
        self._forward()
        return [np.stack([_vector([len(text) % 100, -128, 127])]) for [text] in queries]

    def encode_images(self, images, chunks):
        [image] = images
        self.calls.append(("page", image.mode, image.size, chunks))
        self._forward()
        red = image.getpixel((0, 0))[0]
        return [np.stack([_vector([red - 128, band]) for band in range(chunks)])]


@pytest.fixture
def model(monkeypatch) -> _ScriptedModel:
    scripted = _ScriptedModel()
    monkeypatch.setattr(server, "_embedder", server.PageEmbedder(scripted, "cpu"))
    return scripted


@pytest.fixture
def client() -> TestClient:
    return TestClient(server.app)


def test_the_server_pins_the_shipped_spec_and_the_clients_band_counts():
    spec = get_inference_service_spec("pplx_page_embed")

    assert (server.MODEL_ID, server.MODEL_REVISION, server.DIMENSION) == (
        spec.model_id,
        spec.model_revision,
        spec.output_dimension,
    )
    assert server.BAND_COUNTS == PPLX_PAGE_BAND_COUNTS == (1, 2, 4, 8, 16, 32)
    assert (server.MAX_QUERIES, server.MAX_QUERY_CHARS) == (16, 8000)


@pytest.mark.parametrize("value", ["cpu", "cuda"])
def test_a_supported_device_is_taken_as_given(value):
    assert server.resolve_device(value) == value


@pytest.mark.parametrize("value", ["rocm", "cuda:0", "gpu", ""])
def test_any_other_device_is_refused_by_name(value):
    with pytest.raises(RuntimeError) as refused:
        server.resolve_device(value)

    assert str(refused.value) == f"DEVICE must be cpu or cuda, not {value!r}"


def test_health_names_the_model_and_where_it_runs(client, model):
    response = client.get("/health")

    assert (response.status_code, response.json()) == (
        200,
        {
            "status": "ready",
            "model": "perplexity-ai/pplx-embed-v2-context-0.6b",
            "model_revision": "91073e9a1fa6f797033647ee7acc6ff27aad77fb",
            "dimension": 1024,
            "device": "cpu",
        },
    )
    assert model.calls == []


def test_query_texts_come_back_one_row_each_in_order(client, model):
    response = client.post(
        "/v1/embeddings",
        json={"model": server.MODEL_ID, "input": ["reef", "the atlas"]},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert {key: body[key] for key in ("object", "model", "model_revision")} == {
        "object": "list",
        "model": server.MODEL_ID,
        "model_revision": server.MODEL_REVISION,
    }
    assert [
        (row["object"], row["index"], len(row["embedding"]), row["embedding"][:4])
        for row in body["data"]
    ] == [
        ("embedding", 0, 1024, [4, -128, 127, 0]),
        ("embedding", 1, 1024, [9, -128, 127, 0]),
    ]
    assert model.calls == [("queries", [["reef"], ["the atlas"]], 16)]


def test_a_page_comes_back_one_row_per_band_top_to_bottom(client, model):
    response = client.post(
        "/v1/embeddings", json=_page_body(_url(_png(colour=(150, 0, 0))), bands=4)
    )

    assert response.status_code == 200, response.text
    assert [
        (row["index"], len(row["embedding"]), row["embedding"][:3])
        for row in response.json()["data"]
    ] == [(band, 1024, [22, band, 0]) for band in range(4)]
    assert model.calls == [("page", "RGB", (12, 16), 4)]


def test_a_page_with_transparency_reaches_the_model_as_rgb(client, model):
    buffer = io.BytesIO()
    Image.new("RGBA", (9, 7), (140, 0, 0, 128)).save(buffer, "PNG")

    response = client.post(
        "/v1/embeddings", json=_page_body(_url(buffer.getvalue()), bands=1)
    )

    assert response.status_code == 200, response.text
    assert model.calls == [("page", "RGB", (9, 7), 1)]
    assert response.json()["data"][0]["embedding"][:2] == [12, 0]


@pytest.mark.parametrize(
    "body, message",
    [
        (
            {"model": "x/y", "input": ["a"]},
            "Value error, model must be perplexity-ai/pplx-embed-v2-context-0.6b, "
            "not 'x/y'",
        ),
        ({}, "Value error, send query texts as input or one page as messages"),
        (
            {**_page_body(), "input": ["a"]},
            "Value error, send query texts as input or one page as messages",
        ),
        (
            {"input": ["a"], "bands": 8},
            "Value error, bands applies to a page image, not query texts",
        ),
        ({"input": ["a", "  "]}, "Value error, a query text is empty"),
        (
            {"input": ["x" * 8001]},
            "Value error, a query text holds 8001 characters; the limit is 8000",
        ),
        (
            {"input": []},
            "List should have at least 1 item after validation, not 0",
        ),
        (
            {"input": ["a"] * 17},
            "List should have at most 16 items after validation, not 17",
        ),
        (
            {"messages": _page_body()["messages"]},
            "Value error, bands must be one of (1, 2, 4, 8, 16, 32), not None",
        ),
        (
            _page_body(bands=3),
            "Value error, bands must be one of (1, 2, 4, 8, 16, 32), not 3",
        ),
        (
            {"messages": _page_body()["messages"] * 2, "bands": 8},
            "List should have at most 1 item after validation, not 2",
        ),
        (
            {
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "a"}]}
                ],
                "bands": 8,
            },
            "Input should be 'image_url'",
        ),
    ],
    ids=[
        "another-model",
        "nothing",
        "texts-and-a-page",
        "bands-with-texts",
        "blank-text",
        "long-text",
        "no-texts",
        "too-many-texts",
        "page-without-bands",
        "unaccepted-bands",
        "two-pages",
        "text-part",
    ],
)
def test_a_request_the_model_cannot_embed_is_refused(client, model, body, message):
    response = client.post("/v1/embeddings", json=body)

    assert response.status_code == 422
    assert [error["msg"] for error in response.json()["detail"]][0] == message
    assert model.calls == []


def test_a_text_holding_exactly_the_character_limit_is_embedded(client, model):
    response = client.post("/v1/embeddings", json={"input": ["x" * 8000]})

    assert response.status_code == 200, response.text
    assert model.calls == [("queries", [["x" * 8000]], 16)]


@pytest.mark.parametrize(
    "url, detail",
    [
        (
            "https://example.com/page.png",
            "pplx_page: the image must be a data:<mime>;base64,<bytes> URL",
        ),
        (
            "data:image/png,rawbytes",
            "pplx_page: the image must be a data:<mime>;base64,<bytes> URL",
        ),
        (
            "data:image/png;base64,",
            "pplx_page: the image must be a data:<mime>;base64,<bytes> URL",
        ),
        (
            "data:image/png;base64,@@@@",
            "pplx_page: the image is not valid base64: Only base64 data is allowed",
        ),
        (
            _url(b"not an image at all"),
            "pplx_page: the image does not decode (UnidentifiedImageError): cannot "
            "identify image file",
        ),
    ],
    ids=["remote-url", "not-base64-url", "no-bytes", "bad-base64", "not-an-image"],
)
def test_an_image_that_does_not_decode_is_refused_before_the_model(
    client, model, url, detail
):
    response = client.post("/v1/embeddings", json=_page_body(url))

    assert response.status_code == 400
    assert response.json()["detail"].startswith(detail)
    assert model.calls == []


def test_an_image_over_the_pixel_limit_is_refused_by_its_size(
    client, model, monkeypatch
):
    monkeypatch.setattr(server, "MAX_IMAGE_PIXELS", 191)

    over = client.post("/v1/embeddings", json=_page_body(_url(_png(12, 16))))
    monkeypatch.setattr(server, "MAX_IMAGE_PIXELS", 192)
    at_the_limit = client.post("/v1/embeddings", json=_page_body(_url(_png(12, 16))))

    assert (over.status_code, over.json()) == (
        400,
        {"detail": "pplx_page: the image is 12x16 pixels; the limit is 191 pixels"},
    )
    assert at_the_limit.status_code == 200, at_the_limit.text
    assert model.calls == [("page", "RGB", (12, 16), 8)]


@pytest.mark.parametrize(
    "vectors, message",
    [
        (np.zeros((2, 1023)), "the model returned vectors of shape (2, 1023)"),
        (np.zeros(1024), "the model returned vectors of shape (1024,)"),
        (np.zeros((0, 1024)), "the model returned vectors of shape (0, 1024)"),
        (
            np.full((1, 1024), 0.5),
            "the model returned values outside its 8-bit form",
        ),
        (
            np.full((1, 1024), 128.0),
            "the model returned values outside its 8-bit form",
        ),
        (
            np.full((1, 1024), -129.0),
            "the model returned values outside its 8-bit form",
        ),
    ],
)
def test_output_that_is_not_the_8bit_form_is_refused(vectors, message):
    with pytest.raises(RuntimeError) as refused:
        server.as_rows(vectors)

    assert str(refused.value) == message


def test_the_8bit_form_is_returned_as_integers():
    rows = server.as_rows(np.array([_vector([-128, 127, 5])], dtype=np.float32))

    assert (len(rows), len(rows[0]), rows[0][:4]) == (1, 1024, [-128, 127, 5, 0])
    assert {type(value) for value in rows[0]} == {int}


def test_a_failing_forward_pass_answers_500_naming_the_failure(client, model):
    def broken(images, chunks):
        raise RuntimeError("HIP out of memory")

    model.encode_images = broken

    response = client.post("/v1/embeddings", json=_page_body())

    assert (response.status_code, response.json()) == (
        500,
        {"detail": "pplx_page: inference failed (RuntimeError): HIP out of memory"},
    )


def test_a_model_that_does_not_load_answers_503_naming_the_failure(client, monkeypatch):
    import huggingface_hub

    def missing(repo_id, revision):
        raise FileNotFoundError(f"{repo_id}@{revision} is not in the cache")

    monkeypatch.setattr(server, "_embedder", None)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", missing)
    expected = {
        "detail": "pplx_page: model perplexity-ai/pplx-embed-v2-context-0.6b load "
        "failed (FileNotFoundError): perplexity-ai/pplx-embed-v2-context-0.6b@"
        "91073e9a1fa6f797033647ee7acc6ff27aad77fb is not in the cache"
    }

    health = client.get("/health")
    query = client.post("/v1/embeddings", json={"input": ["a"]})

    assert (health.status_code, health.json()) == (503, expected)
    assert (query.status_code, query.json()) == (503, expected)
    assert server._embedder is None


def test_requests_in_flight_together_reach_the_model_one_at_a_time(client, model):
    model.release.clear()
    colours = [130 + index for index in range(6)]

    def page(red: int) -> list[int]:
        response = client.post(
            "/v1/embeddings", json=_page_body(_url(_png(colour=(red, 0, 0))), bands=1)
        )
        assert response.status_code == 200, response.text
        return response.json()["data"][0]["embedding"][:1]

    def query(length: int) -> list[int]:
        response = client.post("/v1/embeddings", json={"input": ["q" * length]})
        assert response.status_code == 200, response.text
        return response.json()["data"][0]["embedding"][:1]

    with ThreadPoolExecutor(12) as pool:
        pages = [pool.submit(page, red) for red in colours]
        queries = [pool.submit(query, length) for length in range(1, 7)]
        assert model.entered.wait(30)
        # Every other request has had time to reach the model's lock.
        threading.Event().wait(0.5)
        held = model.inside
        model.release.set()
        answers = [future.result(30) for future in pages + queries]

    assert held == 1
    assert model.most_inside == 1
    assert answers == [[red - 128] for red in colours] + [
        [length] for length in range(1, 7)
    ]
    assert len(model.calls) == 12


def test_each_image_variant_defaults_to_the_device_its_torch_serves():
    from cogniverse_cli.images import DEVICE_IMAGE_BUILDS, IMAGE_INPUT_PATHS

    root = Path(__file__).resolve().parents[2]
    dockerfile = (root / "deploy" / "pplx_page_embed" / "Dockerfile").read_text()
    defaults = dict(
        re.findall(
            r"^FROM \$\{\w+\} AS (\w+)-base\nENV DEVICE=(\S+)$", dockerfile, re.M
        )
    )
    repos, built_from, context = DEVICE_IMAGE_BUILDS["pplx_page_embed"]

    assert defaults == {"rocm": "cuda", "cuda": "cuda", "cpu": "cpu"}
    assert repos == {
        "cpu": "cogniverse/pplx-page-embed",
        "cuda": "cogniverse/pplx-page-embed-cuda",
        "rocm": "cogniverse/pplx-page-embed-rocm",
    }
    assert (built_from, context) == ("deploy/pplx_page_embed/Dockerfile", ".")
    assert sorted(IMAGE_INPUT_PATHS["pplx_page_embed"]) == [
        ".dockerignore",
        "deploy/pplx_page_embed/Dockerfile",
        "deploy/pplx_page_embed/requirements.txt",
        "libs/cli/cogniverse_cli/modal_inference/servers/pplx_page.py",
    ]
    assert [
        path
        for path in IMAGE_INPUT_PATHS["pplx_page_embed"]
        if not root.joinpath(path).is_file()
    ] == []
