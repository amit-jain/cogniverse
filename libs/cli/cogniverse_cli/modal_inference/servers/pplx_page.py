"""FastAPI sidecar serving pplx-embed-v2-context page and query vectors.

The model reads a page image whole and returns one vector per horizontal
band of it, top to bottom; a text query gets one vector in the same space.
Every vector is the model's own 8-bit form: 1024 integers in [-128, 127].

``POST /v1/embeddings`` takes one of two bodies:

- ``{"input": [text, ...]}``: one row per query text, in input order.
- ``{"messages": [{"role": "user", "content": [{"type": "image_url",
  "image_url": {"url": "data:image/png;base64,..."}}]}], "bands": 8}``: one
  row per band of that page image. A page too small to hold ``bands`` rows of
  visual tokens returns fewer.

``DEVICE`` (``cpu`` or ``cuda``; ROCm GPUs are ``cuda`` to torch) picks where
the model runs. A GPU the process cannot see refuses the load.
"""

from __future__ import annotations

import base64
import binascii
import io
import logging
import os
import threading
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger("pplx_page_server")
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)

MODEL_ID = "perplexity-ai/pplx-embed-v2-context-0.6b"
MODEL_REVISION = "91073e9a1fa6f797033647ee7acc6ff27aad77fb"
DIMENSION = 1024
# The region counts the model's hosted API accepts.
BAND_COUNTS = (1, 2, 4, 8, 16, 32)
MAX_QUERIES = 16
MAX_QUERY_CHARS = 8000
# Decoded page size refused before the model's processor sees it. A US-letter
# page at 300 dpi is 8.4 million pixels.
MAX_IMAGE_PIXELS = 40_000_000

if configured_model := os.environ.get("MODEL_NAME"):
    if configured_model != MODEL_ID:
        raise RuntimeError(f"MODEL_NAME must equal pinned model {MODEL_ID}")
if configured_revision := os.environ.get("MODEL_REVISION"):
    if configured_revision != MODEL_REVISION:
        raise RuntimeError(
            f"MODEL_REVISION must equal pinned revision {MODEL_REVISION}"
        )


def resolve_device(value: str) -> str:
    """The torch device the model runs on; ROCm GPUs are ``cuda`` to torch."""
    if value not in ("cpu", "cuda"):
        raise RuntimeError(f"DEVICE must be cpu or cuda, not {value!r}")
    return value


DEVICE = resolve_device(os.environ.get("DEVICE", "cpu"))


class ImageUrl(BaseModel):
    url: str = Field(..., min_length=1)


class ImagePart(BaseModel):
    type: Literal["image_url"]
    image_url: ImageUrl


class Message(BaseModel):
    role: Literal["user"]
    content: list[ImagePart] = Field(..., min_length=1, max_length=1)


class EmbeddingsRequest(BaseModel):
    model: str | None = None
    input: list[str] | None = Field(None, min_length=1, max_length=MAX_QUERIES)
    messages: list[Message] | None = Field(None, min_length=1, max_length=1)
    bands: int | None = None

    @model_validator(mode="after")
    def one_kind_of_input(self) -> "EmbeddingsRequest":
        if self.model is not None and self.model != MODEL_ID:
            raise ValueError(f"model must be {MODEL_ID}, not {self.model!r}")
        if (self.input is None) == (self.messages is None):
            raise ValueError("send query texts as input or one page as messages")
        if self.input is not None:
            if self.bands is not None:
                raise ValueError("bands applies to a page image, not query texts")
            for text in self.input:
                if not text.strip():
                    raise ValueError("a query text is empty")
                if len(text) > MAX_QUERY_CHARS:
                    raise ValueError(
                        f"a query text holds {len(text)} characters; the limit "
                        f"is {MAX_QUERY_CHARS}"
                    )
        elif self.bands not in BAND_COUNTS:
            raise ValueError(f"bands must be one of {BAND_COUNTS}, not {self.bands!r}")
        return self


class EmbeddingRow(BaseModel):
    object: Literal["embedding"] = "embedding"
    index: int
    embedding: list[int]


class EmbeddingsResponse(BaseModel):
    object: Literal["list"] = "list"
    model: str
    model_revision: str
    data: list[EmbeddingRow]


class UnreadableImage(ValueError):
    """The request's image is not a base64 data URL of a decodable image."""


def decode_page(url: str):
    """The RGB page image a ``data:<mime>;base64,<bytes>`` URL carries."""
    from PIL import Image

    header, _, encoded = url.partition(",")
    if not header.startswith("data:") or not header.endswith(";base64") or not encoded:
        raise UnreadableImage("the image must be a data:<mime>;base64,<bytes> URL")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise UnreadableImage(f"the image is not valid base64: {exc}") from exc
    try:
        with Image.open(io.BytesIO(raw)) as image:
            width, height = image.size
            if width * height > MAX_IMAGE_PIXELS:
                raise UnreadableImage(
                    f"the image is {width}x{height} pixels; the limit is "
                    f"{MAX_IMAGE_PIXELS} pixels"
                )
            return image.convert("RGB")
    except UnreadableImage:
        raise
    except Exception as exc:
        raise UnreadableImage(
            f"the image does not decode ({type(exc).__name__}): {exc}"
        ) from exc


def as_rows(vectors: Any) -> list[list[int]]:
    """The model's 8-bit vectors as integer rows, refusing any other output."""
    import numpy as np

    rows = np.asarray(vectors, dtype=np.float32)
    if rows.ndim != 2 or rows.shape[0] == 0 or rows.shape[1] != DIMENSION:
        raise RuntimeError(f"the model returned vectors of shape {rows.shape}")
    whole = np.rint(rows)
    if not np.array_equal(rows, whole) or whole.min() < -128 or whole.max() > 127:
        raise RuntimeError("the model returned values outside its 8-bit form")
    return whole.astype(np.int16).tolist()


def load_model(model_dir: str, device: str) -> Any:
    """The checkpoint at ``model_dir`` on ``device``, ready to embed."""
    import torch
    from transformers import AutoModel

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"pplx_page: DEVICE=cuda but torch {torch.__version__} sees no GPU"
        )
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModel.from_pretrained(
        model_dir, trust_remote_code=True, dtype=dtype, attn_implementation="sdpa"
    )
    # The model's image code loads its processor at config._commit_hash,
    # which a load from a directory leaves unset.
    if getattr(model.config, "_commit_hash", None) is None:
        model.config._commit_hash = None
    return model.to(device).eval()


class PageEmbedder:
    """The model, one forward pass at a time."""

    def __init__(self, model: Any, device: str):
        self.model = model
        self.device = device
        self.lock = threading.Lock()

    def embed_queries(self, texts: list[str]) -> list[list[int]]:
        with self.lock:
            vectors = self.model.encode_queries(
                [[text] for text in texts], batch_size=MAX_QUERIES
            )
        return as_rows([vector[0] for vector in vectors])

    def embed_page(self, image: Any, bands: int) -> list[list[int]]:
        with self.lock:
            (vectors,) = self.model.encode_images([image], chunks=bands)
        return as_rows(vectors)


_embedder: PageEmbedder | None = None
_embedder_lock = threading.Lock()


def embedder() -> PageEmbedder:
    global _embedder
    if _embedder is not None:
        return _embedder
    with _embedder_lock:
        if _embedder is None:
            from huggingface_hub import snapshot_download

            model_dir = snapshot_download(MODEL_ID, revision=MODEL_REVISION)
            logger.info("Loading %s@%s on %s", MODEL_ID, MODEL_REVISION, DEVICE)
            _embedder = PageEmbedder(load_model(model_dir, DEVICE), DEVICE)
    return _embedder


def _loaded() -> PageEmbedder:
    try:
        return embedder()
    except Exception as exc:
        logger.exception("model load failed for %s", MODEL_ID)
        raise HTTPException(
            status_code=503,
            detail=f"pplx_page: model {MODEL_ID} load failed "
            f"({type(exc).__name__}): {exc}",
        ) from exc


app = FastAPI(title="cogniverse-pplx-page-embed", version="1.0")


@app.get("/health")
def health() -> dict:
    loaded = _loaded()
    return {
        "status": "ready",
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "dimension": DIMENSION,
        "device": loaded.device,
    }


@app.post("/v1/embeddings", response_model=EmbeddingsResponse)
def embeddings(req: EmbeddingsRequest) -> EmbeddingsResponse:
    page = None
    if req.messages is not None:
        try:
            page = decode_page(req.messages[0].content[0].image_url.url)
        except UnreadableImage as exc:
            raise HTTPException(status_code=400, detail=f"pplx_page: {exc}") from exc
    loaded = _loaded()
    try:
        if page is None:
            rows = loaded.embed_queries(req.input)
        else:
            rows = loaded.embed_page(page, req.bands)
    except Exception as exc:
        logger.exception("embedding failed")
        raise HTTPException(
            status_code=500,
            detail=f"pplx_page: inference failed ({type(exc).__name__}): {exc}",
        ) from exc
    return EmbeddingsResponse(
        model=MODEL_ID,
        model_revision=MODEL_REVISION,
        data=[
            EmbeddingRow(index=index, embedding=row) for index, row in enumerate(rows)
        ],
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8080")),
        log_level="info",
    )
