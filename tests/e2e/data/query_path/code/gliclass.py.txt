"""FastAPI sidecar serving GLiClass zero-shot classification with per-tenant
LoRA adapters.

The gateway asks it which index holds a query's answer. One base checkpoint
is loaded once; a request may name a LoRA adapter (``{"id", "uri"}``) trained
by ``ClassifierFinetuner``, which is loaded on first use and kept in an LRU of
``ADAPTER_SLOTS`` adapters. A request without an adapter is answered by the
base model with every adapter disabled.

``POST /classify`` scores each text against the labels the way the trainer
does: the pipeline's inputs for ``(texts, criteria, instruction)``, the
model's logits over the label slots, softmax. The caller sends the texts as
the adapter saw them in training (the router prefixes its queries).

Adapter URIs: ``file://<dir>`` or a plain directory, and ``s3://bucket/prefix``
read from the object store named by ``MINIO_ENDPOINT`` with
``MINIO_ACCESS_KEY``/``MINIO_SECRET_KEY``.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import threading
from collections import OrderedDict
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger("gliclass_server")
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)

MODEL_ID = "knowledgator/gliclass-v4-edge"
MODEL_REVISION = "885af1af8a07edf4ed34df83ca0d995ed8201283"
ADAPTER_SLOTS = 16
# Queries in one request, scored in one pass under the model lock. Measured on
# CPU: 16 add ~460 MiB to the pod's 3.14 GiB peak, inside its 4224Mi limit,
# and hold the lock ~5 s; 32 add 0.9 GiB, and 600 add 14.5 GiB.
CLASSIFY_MAX_QUERIES = 16

if configured_model := os.environ.get("MODEL_NAME"):
    if configured_model != MODEL_ID:
        raise RuntimeError(f"MODEL_NAME must equal pinned model {MODEL_ID}")
if configured_revision := os.environ.get("MODEL_REVISION"):
    if configured_revision != MODEL_REVISION:
        raise RuntimeError(
            f"MODEL_REVISION must equal pinned revision {MODEL_REVISION}"
        )
_ADAPTER_CACHE = Path(os.environ.get("ADAPTER_CACHE_DIR", "/tmp/gliclass-adapters"))
_CGROUP_CPU_MAX = Path("/sys/fs/cgroup/cpu.max")


class AdapterRef(BaseModel):
    id: str = Field(..., min_length=1)
    uri: str = Field(..., min_length=1)


class ClassifyRequest(BaseModel):
    queries: list[str] = Field(..., min_length=1, max_length=CLASSIFY_MAX_QUERIES)
    instruction: str
    labels: dict[str, str] = Field(..., min_length=2)
    adapter: AdapterRef | None = None
    model: str | None = None

    @field_validator("queries")
    @classmethod
    def non_empty_queries(cls, queries: list[str]) -> list[str]:
        if any(not q.strip() for q in queries):
            raise ValueError("every query must be non-empty")
        return queries

    @field_validator("model")
    @classmethod
    def require_pinned_model(cls, model: str | None) -> str | None:
        if model is not None and model != MODEL_ID:
            raise ValueError(f"model must equal {MODEL_ID}")
        return model


class ClassifyResponse(BaseModel):
    predictions: list[dict[str, float]]
    model: str
    model_revision: str
    adapter_id: str | None


class AdapterUnavailable(Exception):
    """An adapter named by a request could not be loaded."""

    def __init__(self, adapter: AdapterRef, reason: str):
        super().__init__(f"adapter {adapter.id} ({adapter.uri}): {reason}")
        self.adapter = adapter
        self.reason = reason


def cpu_quota_threads(cpu_max: Path) -> int | None:
    """Whole CPUs the cgroup v2 quota grants this process; None without one."""
    try:
        quota, period = cpu_max.read_text().split()
    except FileNotFoundError:
        return None
    if quota == "max":
        return None
    return max(1, math.ceil(int(quota) / int(period)))


ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def _require_adapter_files(path: Path, uri: str) -> Path:
    missing = [name for name in ADAPTER_FILES if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{', '.join(missing)} missing under {uri}")
    return path


def fetch_adapter(uri: str, cache_dir: Path, adapter_id: str) -> Path:
    """The local directory holding the adapter at ``uri``, checked to hold an
    adapter's files before any of it is loaded into the model."""
    parsed = urlparse(uri)
    if parsed.scheme in ("", "file"):
        path = Path(parsed.path if parsed.scheme == "file" else uri)
        return _require_adapter_files(path, uri)
    if parsed.scheme != "s3":
        raise ValueError(f"unsupported adapter URI scheme {parsed.scheme!r}")
    import boto3
    from botocore.config import Config

    endpoint = os.environ.get("MINIO_ENDPOINT")
    if not endpoint:
        raise RuntimeError("s3:// adapters need MINIO_ENDPOINT")
    client = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=os.environ.get("MINIO_ACCESS_KEY"),
        aws_secret_access_key=os.environ.get("MINIO_SECRET_KEY"),
        region_name="us-east-1",
        config=Config(signature_version="s3v4"),
    )
    bucket, prefix = parsed.netloc, parsed.path.strip("/")
    target = cache_dir / adapter_id
    if target.exists():
        shutil.rmtree(target)
    found = False
    for page in client.get_paginator("list_objects_v2").paginate(
        Bucket=bucket, Prefix=f"{prefix}/"
    ):
        for obj in page.get("Contents", []):
            rel = obj["Key"][len(prefix) + 1 :]
            dest = target / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            client.download_file(bucket, obj["Key"], str(dest))
            found = True
    if not found:
        raise FileNotFoundError(f"no objects under {uri}")
    return _require_adapter_files(target, uri)


class Classifier:
    """The base model, its tokenizer pipeline, and the adapters loaded on it.

    ``set_adapter`` and the forward pass run under one lock, so two requests
    naming different adapters never score with each other's weights.
    """

    def __init__(self, model_dir: str, device: str = "cpu"):
        import torch
        from gliclass import GLiClassModel, ZeroShotClassificationPipeline

        threads = cpu_quota_threads(_CGROUP_CPU_MAX)
        if threads is not None:
            torch.set_num_threads(threads)
        # float32: the checkpoint declares bfloat16 but stores its calibrator
        # in float32, which a bfloat16 load would truncate.
        base = GLiClassModel.from_pretrained(model_dir, dtype=torch.float32)
        self.model: Any = base.to(device=device).eval()
        self.pipe = ZeroShotClassificationPipeline(
            self.model,
            model_dir,
            max_length=10**9,
            classification_type="single-label",
            device=device,
            progress_bar=False,
        ).pipe
        self.device = device
        self.adapters: OrderedDict[str, str] = OrderedDict()
        self.lock = threading.Lock()

    def _load_adapter(self, adapter: AdapterRef) -> None:
        from peft import PeftModel

        try:
            path = fetch_adapter(adapter.uri, _ADAPTER_CACHE, adapter.id)
            if isinstance(self.model, PeftModel):
                self.model.load_adapter(str(path), adapter_name=adapter.id)
            else:
                self.model = PeftModel.from_pretrained(
                    self.model, str(path), adapter_name=adapter.id
                )
            self.model.to(self.device).eval()
        except Exception as exc:
            raise AdapterUnavailable(adapter, f"{type(exc).__name__}: {exc}") from exc
        self.adapters[adapter.id] = adapter.uri
        while len(self.adapters) > ADAPTER_SLOTS:
            evicted, _ = self.adapters.popitem(last=False)
            self.model.delete_adapter(evicted)
            logger.info("evicted adapter %s", evicted)

    def _use(self, adapter: AdapterRef | None):
        """Make ``adapter`` (or the base model) the one the next forward uses."""
        if adapter is None:
            return self.model.disable_adapter() if self.adapters else nullcontext()
        known = self.adapters.get(adapter.id)
        if known is not None and known != adapter.uri:
            raise AdapterUnavailable(
                adapter, f"id is loaded from {known}, not {adapter.uri}"
            )
        if known is None:
            self._load_adapter(adapter)
        self.adapters.move_to_end(adapter.id)
        self.model.set_adapter(adapter.id)
        return nullcontext()

    def classify(
        self,
        queries: list[str],
        instruction: str,
        labels: dict[str, str],
        adapter: AdapterRef | None,
    ) -> list[dict[str, float]]:
        import torch

        criteria = list(labels.values())
        with self.lock:
            context = self._use(adapter)
            with context, torch.no_grad():
                inputs = self.pipe.prepare_inputs(
                    queries, criteria, same_labels=True, prompt=instruction
                )
                logits = (
                    self.model(**inputs, max_num_classes=len(criteria))
                    .logits[:, : len(criteria)]
                    .float()
                )
                probs = torch.softmax(logits, dim=-1).tolist()
        return [dict(zip(labels, row)) for row in probs]


_classifier: Classifier | None = None
_classifier_lock = threading.Lock()


def classifier() -> Classifier:
    global _classifier
    if _classifier is not None:
        return _classifier
    with _classifier_lock:
        if _classifier is None:
            from huggingface_hub import snapshot_download

            model_dir = snapshot_download(MODEL_ID, revision=MODEL_REVISION)
            logger.info("Loading GLiClass %s@%s", MODEL_ID, MODEL_REVISION)
            _classifier = Classifier(model_dir)
    return _classifier


app = FastAPI(title="cogniverse-gliclass", version="1.0")


@app.exception_handler(AdapterUnavailable)
def adapter_unavailable(_request, exc: AdapterUnavailable) -> JSONResponse:
    return JSONResponse(
        status_code=424,
        content={
            "error": "adapter_unavailable",
            "adapter_id": exc.adapter.id,
            "adapter_uri": exc.adapter.uri,
            "reason": exc.reason,
        },
    )


@app.get("/health")
def health() -> dict:
    try:
        loaded = classifier()
    except Exception as exc:
        logger.exception("readiness model load failed for %s", MODEL_ID)
        raise HTTPException(
            status_code=503,
            detail=f"gliclass: model {MODEL_ID} load failed ({type(exc).__name__}): {exc}",
        ) from exc
    return {
        "status": "ready",
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "adapters_loaded": len(loaded.adapters),
    }


@app.post("/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest) -> ClassifyResponse:
    try:
        loaded = classifier()
    except Exception as exc:
        logger.exception("model load failed for %s", MODEL_ID)
        raise HTTPException(
            status_code=503,
            detail=f"gliclass: model {MODEL_ID} load failed ({type(exc).__name__}): {exc}",
        ) from exc
    try:
        predictions = loaded.classify(
            req.queries, req.instruction, req.labels, req.adapter
        )
    except AdapterUnavailable:
        raise
    except Exception as exc:
        logger.exception("classify failed (adapter=%s)", req.adapter)
        raise HTTPException(
            status_code=500,
            detail=f"gliclass: inference failed ({type(exc).__name__}): {exc}",
        ) from exc
    return ClassifyResponse(
        predictions=predictions,
        model=MODEL_ID,
        model_revision=MODEL_REVISION,
        adapter_id=req.adapter.id if req.adapter else None,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8080")),
        log_level="info",
    )
