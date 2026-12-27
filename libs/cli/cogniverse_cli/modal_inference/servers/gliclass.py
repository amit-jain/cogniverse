"""FastAPI sidecar serving GLiClass zero-shot classification with per-tenant
LoRA adapters.

The gateway asks it which index holds a query's answer and whether the query
needs several steps. One base checkpoint is loaded once; each question of a
request may name a LoRA adapter (``{"id", "uri"}``) trained by
``ClassifierFinetuner``, which is loaded on first use and kept in an LRU of
``ADAPTER_SLOTS`` adapters, each on its own copy of the model's modules over
the one set of base weights. A question without an adapter is answered by the
base model.

``POST /classify`` answers every question of a request about the request's
texts, or about the question's own ``queries`` when it carries them. Questions
that share an adapter (or the base model) are scored together, their rows in
one forward pass of at most ``CLASSIFY_MAX_QUERIES`` rows, so a request costs
one pass per adapter it names, not one per question. It scores each text
against the labels the way the trainer does: the pipeline's inputs for
``(text, criteria, instruction)``, the model's logits over the question's
label slots, softmax. The caller sends the texts as the adapters saw them in
training (the router prefixes its queries).

``DEVICE`` (``cpu`` or ``cuda``; ROCm GPUs are ``cuda`` to torch) picks where
the model runs. A GPU the process cannot see refuses the load.

Adapter URIs: ``file://<dir>`` or a plain directory, and ``s3://bucket/prefix``
read from the object store named by ``MINIO_ENDPOINT`` with
``MINIO_ACCESS_KEY``/``MINIO_SECRET_KEY``.
"""

from __future__ import annotations

import copy
import logging
import math
import os
import shutil
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator, model_validator

logger = logging.getLogger("gliclass_server")
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)

MODEL_ID = "knowledgator/gliclass-v4-edge"
MODEL_REVISION = "885af1af8a07edf4ed34df83ca0d995ed8201283"
ADAPTER_SLOTS = 16
# Queries in one request, and rows scored in one pass under the model lock.
# Measured on CPU: 16 add ~460 MiB to the pod's 3.14 GiB peak, inside its
# 4224Mi limit, and hold the lock ~5 s a pass; 32 add 0.9 GiB, and 600 add
# 14.5 GiB.
CLASSIFY_MAX_QUERIES = 16
# Characters of all queries in one request, and of the rows of one pass. A
# pass's memory grows with them; measured on CPU: 3,000 add ~260 MiB, 12,000
# add 1.2 GiB, 48,000 add 3.8 GiB.
CLASSIFY_MAX_CHARS = 4000
CLASSIFY_MAX_QUESTIONS = 5

if configured_model := os.environ.get("MODEL_NAME"):
    if configured_model != MODEL_ID:
        raise RuntimeError(f"MODEL_NAME must equal pinned model {MODEL_ID}")
if configured_revision := os.environ.get("MODEL_REVISION"):
    if configured_revision != MODEL_REVISION:
        raise RuntimeError(
            f"MODEL_REVISION must equal pinned revision {MODEL_REVISION}"
        )
_ADAPTER_CACHE = Path(os.environ.get("ADAPTER_CACHE_DIR", "/tmp/gliclass-adapters"))


def resolve_device(value: str) -> str:
    """The torch device the model runs on; ROCm GPUs are ``cuda`` to torch."""
    if value not in ("cpu", "cuda"):
        raise RuntimeError(f"DEVICE must be cpu or cuda, not {value!r}")
    return value


DEVICE = resolve_device(os.environ.get("DEVICE", "cpu"))
_CGROUP_CPU_MAX = Path("/sys/fs/cgroup/cpu.max")


class AdapterRef(BaseModel):
    id: str = Field(..., min_length=1)
    uri: str = Field(..., min_length=1)


def _scoreable_queries(queries: list[str]) -> list[str]:
    if any(not q.strip() for q in queries):
        raise ValueError("every query must be non-empty")
    total = sum(len(q) for q in queries)
    if total > CLASSIFY_MAX_CHARS:
        raise ValueError(
            f"queries hold {total} characters, more than {CLASSIFY_MAX_CHARS}"
        )
    return queries


class Question(BaseModel):
    """``queries``, when given, are the texts this question is asked about in
    place of the request's, one for each of the request's."""

    instruction: str
    labels: dict[str, str] = Field(..., min_length=2)
    adapter: AdapterRef | None = None
    queries: list[str] | None = Field(
        None, min_length=1, max_length=CLASSIFY_MAX_QUERIES
    )

    @field_validator("queries")
    @classmethod
    def scoreable_queries(cls, queries: list[str] | None) -> list[str] | None:
        return None if queries is None else _scoreable_queries(queries)


class ClassifyRequest(BaseModel):
    queries: list[str] = Field(..., min_length=1, max_length=CLASSIFY_MAX_QUERIES)
    questions: list[Question] = Field(
        ..., min_length=1, max_length=CLASSIFY_MAX_QUESTIONS
    )
    model: str | None = None

    @field_validator("queries")
    @classmethod
    def non_empty_queries(cls, queries: list[str]) -> list[str]:
        return _scoreable_queries(queries)

    @model_validator(mode="after")
    def one_text_of_a_question_per_query(self) -> "ClassifyRequest":
        for position, question in enumerate(self.questions):
            if question.queries is not None and len(question.queries) != len(
                self.queries
            ):
                raise ValueError(
                    f"question {position} holds {len(question.queries)} queries, "
                    f"not the request's {len(self.queries)}"
                )
        return self

    @field_validator("model")
    @classmethod
    def require_pinned_model(cls, model: str | None) -> str | None:
        if model is not None and model != MODEL_ID:
            raise ValueError(f"model must equal {MODEL_ID}")
        return model


class Answer(BaseModel):
    predictions: list[dict[str, float]]
    adapter_id: str | None


class ClassifyResponse(BaseModel):
    answers: list[Answer]
    model: str
    model_revision: str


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


def passes(rows: list[tuple[int, str]]) -> list[list[tuple[int, str]]]:
    """``rows`` (question position, text) in order, split into forward passes
    of at most ``CLASSIFY_MAX_QUERIES`` rows holding at most
    ``CLASSIFY_MAX_CHARS`` characters."""
    split: list[list[tuple[int, str]]] = []
    held = 0
    for row in rows:
        if (
            not split
            or len(split[-1]) == CLASSIFY_MAX_QUERIES
            or held + len(row[1]) > CLASSIFY_MAX_CHARS
        ):
            split.append([])
            held = 0
        split[-1].append(row)
        held += len(row[1])
    return split


class Classifier:
    """The base model, its tokenizer pipeline, and the adapters loaded on it.

    Each adapter is loaded onto its own copy of the model's modules, which
    share the base weights, so a pass switches no adapter and costs the same
    however many are loaded. A request's loads and forward passes run under
    one lock.
    """

    def __init__(self, model_dir: str, device: str = "cpu"):
        import torch
        from gliclass import GLiClassModel, ZeroShotClassificationPipeline

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                f"gliclass: DEVICE=cuda but torch {torch.__version__} sees no GPU"
            )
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
        self.adapted: dict[str, Any] = {}
        self.lock = threading.Lock()

    def _load_adapter(self, adapter: AdapterRef) -> None:
        from peft import PeftModel

        try:
            path = fetch_adapter(adapter.uri, _ADAPTER_CACHE, adapter.id)
            shared = {
                id(weights): weights
                for weights in (*self.model.parameters(), *self.model.buffers())
            }
            adapted = PeftModel.from_pretrained(
                copy.deepcopy(self.model, shared), str(path), adapter_name=adapter.id
            )
            adapted.to(self.device).eval()
        except Exception as exc:
            raise AdapterUnavailable(adapter, f"{type(exc).__name__}: {exc}") from exc
        self.adapted[adapter.id] = adapted
        self.adapters[adapter.id] = adapter.uri
        while len(self.adapters) > ADAPTER_SLOTS:
            evicted, _ = self.adapters.popitem(last=False)
            del self.adapted[evicted]
            logger.info("evicted adapter %s", evicted)

    def _ensure_loaded(self, adapter: AdapterRef) -> None:
        """Load ``adapter`` unless it is, and mark it the most recently used."""
        known = self.adapters.get(adapter.id)
        if known is not None and known != adapter.uri:
            raise AdapterUnavailable(
                adapter, f"id is loaded from {known}, not {adapter.uri}"
            )
        if known is None:
            self._load_adapter(adapter)
        self.adapters.move_to_end(adapter.id)

    def _score(
        self, rows: list[tuple[int, str]], questions: list[Question]
    ) -> list[dict[str, float]]:
        """Each row's probability of every label of its question, from one
        forward pass of the model the rows' questions share: the copy their
        adapter is loaded on, or the base model."""
        import torch

        asked = [questions[position] for position, _ in rows]
        criteria = [list(question.labels.values()) for question in asked]
        adapter = asked[0].adapter
        model = self.adapted[adapter.id] if adapter else self.model
        with torch.no_grad():
            inputs = self.pipe.prepare_inputs(
                [text for _, text in rows],
                criteria,
                same_labels=False,
                prompt=[question.instruction for question in asked],
            )
            logits = model(
                **inputs, max_num_classes=max(len(labels) for labels in criteria)
            ).logits.float()
            return [
                dict(
                    zip(
                        question.labels,
                        torch.softmax(row[: len(question.labels)], dim=-1).tolist(),
                    )
                )
                for question, row in zip(asked, logits)
            ]

    def classify(
        self, queries: list[str], questions: list[Question]
    ) -> list[list[dict[str, float]]]:
        """Per question, the probability of every label of that question for
        each of its texts (its own ``queries``, else ``queries``), scored
        under the question's adapter. Questions sharing an adapter share
        their forward passes."""
        answers: list[list[dict[str, float]]] = [[] for _ in questions]
        sharing: dict[str | None, list[tuple[int, str]]] = {}
        with self.lock:
            for position, question in enumerate(questions):
                if question.adapter is not None:
                    self._ensure_loaded(question.adapter)
                sharing.setdefault(
                    question.adapter.id if question.adapter else None, []
                ).extend((position, text) for text in question.queries or queries)
            for rows in sharing.values():
                for scored in passes(rows):
                    for (position, _), probabilities in zip(
                        scored, self._score(scored, questions)
                    ):
                        answers[position].append(probabilities)
        return answers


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
            logger.info(
                "Loading GLiClass %s@%s on %s", MODEL_ID, MODEL_REVISION, DEVICE
            )
            _classifier = Classifier(model_dir, DEVICE)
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
        "device": loaded.device,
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
        answers = loaded.classify(req.queries, req.questions)
    except AdapterUnavailable:
        raise
    except Exception as exc:
        logger.exception(
            "classify failed (adapters=%s)", [q.adapter for q in req.questions]
        )
        raise HTTPException(
            status_code=500,
            detail=f"gliclass: inference failed ({type(exc).__name__}): {exc}",
        ) from exc
    return ClassifyResponse(
        answers=[
            Answer(
                predictions=predictions,
                adapter_id=question.adapter.id if question.adapter else None,
            )
            for question, predictions in zip(req.questions, answers)
        ],
        model=MODEL_ID,
        model_revision=MODEL_REVISION,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8080")),
        log_level="info",
    )
