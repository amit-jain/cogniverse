"""LoRA training of a GLiClass zero-shot classifier as the source router.

The encoder's attention and feed-forward linears get LoRA adapters; every
module outside the encoder (projectors, scorer, calibrator) trains fully and is
saved with the adapter, and the logit scale keeps its pretrained value.
Training scores a batch exactly as serving does: the
pipeline's prompt (labels, instruction, ``search: <query>``) and the model's
logits over a label set, with cross-entropy against the example's label.
Serving scores a tenant's sources, a subset of the router labels, so a run
for one tenant scores every batch over that tenant's sources and a run
without one scores each batch over a random subset holding the batch's
labels. Every epoch is scored on a validation set the same way, and the saved
adapter is the best epoch; comparing it with the starting weights is
promotion's job.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from cogniverse_core.common.router_vocabulary import ROUTER_QUERY_PREFIX
from cogniverse_finetuning.dataset.router_dataset import RouterExample
from cogniverse_finetuning.training.errors import LoRAApplicationError

logger = logging.getLogger(__name__)

LORA_TARGET_MODULES = ("query_proj", "key_proj", "value_proj", "dense")
ROUTER_LABELS_FILE = "router_labels.json"
ADAPTER_DIR = "adapter"
# Queries scored in one forward pass. One pass over 1,400 queries reserved
# 32 GiB on the GPU and ran for two minutes.
SCORING_BATCH = 16

# Weight init and dropout draw from torch's process-wide generator, so
# trainings and model loads in one process take turns: a load during a
# training would shift that training's random draws.
_TORCH_RNG_LOCK = threading.RLock()


@dataclass(frozen=True)
class RouterLabels:
    """The instruction and each label's criterion text, in label order."""

    instruction: str
    criteria: Dict[str, str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RouterLabels":
        return cls(instruction=data["instruction"], criteria=dict(data["criteria"]))

    def subset(self, names: Sequence[str]) -> "RouterLabels":
        """These labels kept to ``names``, in this label order."""
        unknown = sorted(set(names) - set(self.criteria))
        if unknown:
            raise ValueError(f"labels {unknown} are not among {list(self.criteria)}")
        return RouterLabels(
            self.instruction,
            {name: text for name, text in self.criteria.items() if name in names},
        )


def random_label_set(
    needed: Sequence[str], labels: RouterLabels, rng: random.Random
) -> tuple[str, ...]:
    """A label set holding ``needed`` and random others, in label order: at
    least two labels, every size up to all of them equally likely."""
    names = list(labels.criteria)
    held = set(needed)
    size = rng.randint(max(2, len(held)), len(names))
    held |= set(rng.sample(sorted(set(names) - held), size - len(held)))
    return tuple(name for name in names if name in held)


def batch_label_set(
    needed: Sequence[str],
    labels: RouterLabels,
    serving: Optional[Sequence[str]],
    always: Sequence[str],
    rng: random.Random,
) -> tuple[str, ...]:
    """The label set examples labelled ``needed`` are scored over: ``serving``
    (a tenant's labels) when given, else a random set holding ``needed`` and
    ``always``, the labels the router asks whatever the tenant's others are."""
    if serving:
        return tuple(labels.subset(serving).criteria)
    return random_label_set([*needed, *always], labels, rng)


def holdout_label_sets(
    examples: Sequence[RouterExample],
    labels: RouterLabels,
    serving: Optional[Sequence[str]],
    seed: int,
    always: Sequence[str] = (),
) -> List[tuple[str, ...]]:
    """The label set each example is scored over (``batch_label_set`` of its
    label), the random ones drawn from ``seed``."""
    rng = random.Random(seed)
    return [batch_label_set([e.label], labels, serving, always, rng) for e in examples]


class ClassifierFinetuner:
    """Train, save and reload a GLiClass LoRA router adapter."""

    def __init__(self, base_model: str, output_dir: str):
        self.base_model = base_model
        self.output_dir = output_dir
        self._model = None
        self._pipe = None
        self._labels: Optional[RouterLabels] = None

    async def train(
        self,
        examples: Sequence[RouterExample],
        labels: RouterLabels,
        config: Dict[str, Any],
        validation: Sequence[RouterExample],
    ) -> Dict[str, Any]:
        """Train on ``examples`` and save, under ``<output_dir>/adapter`` with
        ``router_labels.json`` beside it, the trained epoch scoring best on
        ``validation``: highest accuracy, then lowest mean cross-entropy, then
        the earliest. Epoch 0, the starting weights, is scored too and is
        saved only when ``epochs`` is 0. ``config["serving_labels"]`` (a
        tenant's sources) is the label set every batch and validation example
        is scored over; without it each batch draws a random label set
        holding its labels and ``config["always_labels"]``.

        Returns ``{"adapter_path", "metrics": {"epochs", "validation",
        "best_epoch", "wrapped_linears", "trainable_params", "head_params"}}``;
        ``validation`` rows are ``{"epoch", "accuracy", "loss"}``.
        """
        if not validation:
            raise ValueError(
                "router training needs validation examples to choose the best epoch"
            )
        serving = config.get("serving_labels")
        allowed = (
            list(labels.subset(serving).criteria) if serving else list(labels.criteria)
        )
        labels.subset(config.get("always_labels") or ())
        for name, rows in (("examples", examples), ("validation examples", validation)):
            unknown = sorted({e.label for e in rows} - set(allowed))
            if unknown:
                raise ValueError(f"{name} carry labels {unknown} outside {allowed}")
        shared = sorted({e.group for e in validation} & {e.group for e in examples})
        if shared:
            raise ValueError(
                f"validation examples share groups {shared} with the training examples"
            )
        return await asyncio.to_thread(
            self._train_locked, list(examples), labels, config, list(validation)
        )

    def _train_locked(self, examples, labels, config, validation):
        with _TORCH_RNG_LOCK:
            return self._train(examples, labels, config, validation)

    def _train(
        self,
        examples: List[RouterExample],
        labels: RouterLabels,
        config: Dict[str, Any],
        validation: List[RouterExample],
    ) -> Dict[str, Any]:
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from peft.tuners.lora import LoraLayer

        seed = int(config["seed"])
        torch.manual_seed(seed)
        device = config.get("device") or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                f"classifier training was given device {device!r}, but torch "
                "sees no GPU"
            )
        model, pipe = _load_base(self.base_model, device)

        targets = list(config.get("target_modules", LORA_TARGET_MODULES))
        heads = [
            name
            for name, module in (
                *model.named_children(),
                *model.model.named_children(),
            )
            if name not in ("model", "encoder_model")
            and any(True for _ in module.parameters())
        ]
        init_adapter_dir = config.get("init_adapter_dir")
        if init_adapter_dir is not None:
            _require_matching_shared_adapter(init_adapter_dir, labels, config)
        try:
            if init_adapter_dir is None:
                lora_config = LoraConfig(
                    r=int(config["lora_r"]),
                    lora_alpha=int(config["lora_alpha"]),
                    lora_dropout=float(config["lora_dropout"]),
                    target_modules=r".*encoder_model\..*\.("
                    + "|".join(targets)
                    + r")$",
                    modules_to_save=heads,
                )
                peft_model = get_peft_model(model, lora_config)
            else:
                peft_model = PeftModel.from_pretrained(
                    model, init_adapter_dir, is_trainable=True
                )
        except Exception as exc:
            raise LoRAApplicationError(self.base_model, targets) from exc
        peft_model.to(device)

        wrapped = sum(1 for m in peft_model.modules() if isinstance(m, LoraLayer))
        lora_params = [
            p
            for n, p in peft_model.named_parameters()
            if "lora_" in n and p.requires_grad
        ]
        head_params = [
            p
            for n, p in peft_model.named_parameters()
            if "modules_to_save" in n and p.requires_grad
        ]
        optimizer = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": float(config["learning_rate"])},
                {"params": head_params, "lr": float(config["head_learning_rate"])},
            ]
        )
        serving = config.get("serving_labels")
        always = tuple(config.get("always_labels") or ())
        validation_sets = holdout_label_sets(
            validation, labels, serving, seed + 1, always
        )
        rng = random.Random(seed)
        batch_size = int(config["batch_size"])
        epochs = []
        scores = [
            _validation_score(
                peft_model, pipe, validation, validation_sets, labels, batch_size, 0
            )
        ]
        best = _trainable_state(peft_model)
        for epoch in range(1, int(config["epochs"]) + 1):
            peft_model.train()
            order = list(range(len(examples)))
            rng.shuffle(order)
            total = 0.0
            for start in range(0, len(order), batch_size):
                batch = order[start : start + batch_size]
                label_set = batch_label_set(
                    [examples[i].label for i in batch], labels, serving, always, rng
                )
                logits = _logits(
                    peft_model,
                    pipe,
                    [examples[i].query for i in batch],
                    labels.subset(label_set),
                )
                loss = torch.nn.functional.cross_entropy(
                    logits,
                    torch.tensor(
                        [label_set.index(examples[i].label) for i in batch],
                        device=logits.device,
                    ),
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(batch)
            epochs.append({"epoch": epoch, "train_loss": round(total / len(order), 6)})
            scores.append(
                _validation_score(
                    peft_model,
                    pipe,
                    validation,
                    validation_sets,
                    labels,
                    batch_size,
                    epoch,
                )
            )
            logger.info(
                "router adapter epoch %d loss %.4f validation accuracy %.4f loss %.4f",
                epoch,
                epochs[-1]["train_loss"],
                scores[-1]["accuracy"],
                scores[-1]["loss"],
            )
            if _best_epoch(scores) == epoch:
                best = _trainable_state(peft_model)

        best_epoch = _best_epoch(scores)
        _restore_trainable_state(peft_model, best)
        peft_model.eval()
        adapter_path = Path(self.output_dir) / ADAPTER_DIR
        adapter_path.mkdir(parents=True, exist_ok=True)
        peft_model.save_pretrained(str(adapter_path))
        (adapter_path / ROUTER_LABELS_FILE).write_text(
            json.dumps(labels.to_dict(), indent=2)
        )
        self._model, self._pipe, self._labels = peft_model, pipe, labels
        return {
            "adapter_path": str(adapter_path),
            "metrics": {
                "device": device,
                "epochs": epochs,
                "validation": scores,
                "best_epoch": best_epoch,
                "wrapped_linears": wrapped,
                "trainable_params": sum(p.numel() for p in lora_params + head_params),
                "head_params": sum(p.numel() for p in head_params),
            },
        }

    def last_model_predictions(self, queries: Sequence[str]) -> List[Dict[str, float]]:
        """Predictions of the model this finetuner just trained, in memory."""
        if self._model is None:
            raise RuntimeError("no model trained yet in this ClassifierFinetuner")
        return _probabilities(self._model, self._pipe, queries, self._labels)

    @staticmethod
    def load(model_dir: str, adapter_dir: Optional[str], device: str = "cpu"):
        """The base model, with the adapter applied when one is given. Blocks
        while a training runs in this process; call it off the event loop."""
        from peft import PeftModel

        with _TORCH_RNG_LOCK:
            model, _ = _load_base(model_dir, device)
            if adapter_dir is None:
                return model
            return PeftModel.from_pretrained(model, adapter_dir).to(device).eval()

    @staticmethod
    def predict(
        model_dir: str,
        adapter_dir: Optional[str],
        queries: Sequence[str],
        labels: RouterLabels,
        device: str = "cpu",
    ) -> List[Dict[str, float]]:
        """Per query, each label's probability, in label order. Blocks while
        a training runs in this process; call it off the event loop."""
        model = ClassifierFinetuner.load(model_dir, adapter_dir, device)
        _, pipe = _load_base_pipe(model, model_dir, device)
        return _probabilities(model, pipe, queries, labels)

    @staticmethod
    def predict_sets(
        model_dir: str,
        adapter_dir: Optional[str],
        queries: Sequence[str],
        label_sets: Sequence[Sequence[str]],
        labels: RouterLabels,
        device: str = "cpu",
    ) -> List[Dict[str, float]]:
        """Per query, the probability of each label of its own label set, in
        label order; the model loads once. Blocks while a training runs in
        this process; call it off the event loop."""
        if len(label_sets) != len(queries):
            raise ValueError(f"{len(label_sets)} label sets for {len(queries)} queries")
        model = ClassifierFinetuner.load(model_dir, adapter_dir, device)
        _, pipe = _load_base_pipe(model, model_dir, device)
        predictions: List[Dict[str, float]] = [{} for _ in queries]
        for label_set, positions in _by_label_set(label_sets).items():
            scored = _probabilities(
                model, pipe, [queries[i] for i in positions], labels.subset(label_set)
            )
            for position, prediction in zip(positions, scored):
                predictions[position] = prediction
        return predictions


def _require_matching_shared_adapter(
    adapter_dir: str, labels: RouterLabels, config: Dict[str, Any]
) -> None:
    """A tenant run continues the shared adapter only with its LoRA shape and
    its router labels; anything else would train a different classifier."""
    saved = json.loads((Path(adapter_dir) / "adapter_config.json").read_text())
    wanted = (int(config["lora_r"]), int(config["lora_alpha"]))
    if (saved["r"], saved["lora_alpha"]) != wanted:
        raise ValueError(
            f"shared adapter {adapter_dir} was trained with lora_r={saved['r']}, "
            f"lora_alpha={saved['lora_alpha']}, not lora_r={wanted[0]}, "
            f"lora_alpha={wanted[1]}"
        )
    stored = RouterLabels.from_dict(
        json.loads((Path(adapter_dir) / ROUTER_LABELS_FILE).read_text())
    )
    if stored != labels:
        raise ValueError(
            f"shared adapter {adapter_dir} was trained with other router labels "
            "than this run's"
        )


def _load_base(model_dir: str, device: str):
    import torch
    from gliclass import GLiClassModel

    # float32 at load: gliclass-v4-edge declares bfloat16 but stores its
    # calibrator in float32, which a bfloat16 load would truncate.
    model = GLiClassModel.from_pretrained(model_dir, dtype=torch.float32)
    return _load_base_pipe(model.to(device=device), model_dir, device)


def _load_base_pipe(model, model_dir: str, device: str):
    from gliclass import ZeroShotClassificationPipeline

    pipe = ZeroShotClassificationPipeline(
        model,
        model_dir,
        max_length=10**9,
        classification_type="single-label",
        device=device,
        progress_bar=False,
    ).pipe
    return model, pipe


def _logits(model, pipe, queries: Sequence[str], labels: RouterLabels):
    texts = [f"{ROUTER_QUERY_PREFIX}{q}" for q in queries]
    criteria = list(labels.criteria.values())
    inputs = pipe.prepare_inputs(
        texts, criteria, same_labels=True, prompt=labels.instruction
    )
    return (
        model(**inputs, max_num_classes=len(criteria))
        .logits[:, : len(criteria)]
        .float()
    )


def _best_epoch(scores: Sequence[Dict[str, Any]]) -> int:
    """The trained epoch with the highest validation accuracy, then the
    lowest loss, then the earliest; epoch 0 when no epoch trained."""
    trained = [s for s in scores if s["epoch"] > 0] or scores
    return min(trained, key=lambda s: (-s["accuracy"], s["loss"], s["epoch"]))["epoch"]


def _by_label_set(label_sets: Sequence[tuple]) -> Dict[tuple, List[int]]:
    """Positions grouped by their label set, in first-seen order."""
    groups: Dict[tuple, List[int]] = {}
    for index, label_set in enumerate(label_sets):
        groups.setdefault(tuple(label_set), []).append(index)
    return groups


def _validation_score(model, pipe, validation, label_sets, labels, batch_size, epoch):
    import torch

    model.eval()
    right, loss = 0, 0.0
    with torch.no_grad():
        for label_set, positions in _by_label_set(label_sets).items():
            for start in range(0, len(positions), batch_size):
                batch = [validation[i] for i in positions[start : start + batch_size]]
                logits = _logits(
                    model, pipe, [e.query for e in batch], labels.subset(label_set)
                )
                targets = torch.tensor(
                    [label_set.index(e.label) for e in batch], device=logits.device
                )
                loss += torch.nn.functional.cross_entropy(
                    logits, targets, reduction="sum"
                ).item()
                right += int((logits.argmax(dim=-1) == targets).sum().item())
    return {
        "epoch": epoch,
        "accuracy": round(right / len(validation), 6),
        "loss": round(loss / len(validation), 6),
    }


def _trainable_state(model) -> Dict[str, Any]:
    return {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def _restore_trainable_state(model, state: Dict[str, Any]) -> None:
    import torch

    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in state.items():
            params[name].copy_(value)


def _probabilities(model, pipe, queries, labels) -> List[Dict[str, float]]:
    import torch

    model.eval()
    probs: List[List[float]] = []
    with torch.no_grad():
        for start in range(0, len(queries), SCORING_BATCH):
            batch = queries[start : start + SCORING_BATCH]
            probs += torch.softmax(_logits(model, pipe, batch, labels), dim=-1).tolist()
    return [dict(zip(labels.criteria, row)) for row in probs]
