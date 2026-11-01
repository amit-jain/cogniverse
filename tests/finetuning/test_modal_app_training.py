"""The Modal training functions build the trl trainers the lockfile pins.

The function bodies run in-process through ``Function.local()``; nothing is
deployed. The image must install the package versions ``uv.lock`` pins.
"""

import io
import json
import math
import re
import tarfile
import tomllib
from pathlib import Path

import pytest

from cogniverse_finetuning.training import modal_app

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _pypi_locked_versions() -> dict[str, list[str]]:
    """Every PyPI-sourced version ``uv.lock`` holds, keyed by package name.

    The PyTorch-index builds of torch (``+cpu``, ``+cu128``, ``+rocm6.4``) are
    excluded; the Modal image installs from PyPI.
    """
    lock = tomllib.loads((_REPO_ROOT / "uv.lock").read_text())
    versions: dict[str, list[str]] = {}
    for package in lock["package"]:
        if package.get("source", {}).get("registry") == "https://pypi.org/simple":
            versions.setdefault(package["name"], []).append(package["version"])
    return versions


def _image_specs() -> dict[str, tuple[str, str]]:
    specs = {}
    for spec in modal_app.IMAGE_PACKAGES:
        name, operator, version = re.fullmatch(
            r"([A-Za-z0-9._-]+)(==|>=|<=|~=|!=|>|<)(.+)", spec
        ).groups()
        specs[name] = (operator, version)
    return specs


def _adapter_members(adapter_bytes: bytes, extract_to: Path) -> list[str]:
    with tarfile.open(fileobj=io.BytesIO(adapter_bytes), mode="r:gz") as tar:
        tar.extractall(extract_to, filter="data")
    return sorted(p.name for p in (extract_to / "adapter").iterdir())


def test_image_pins_every_locked_package_to_the_locked_version():
    locked = _pypi_locked_versions()
    specs = _image_specs()

    assert len(specs) == len(modal_app.IMAGE_PACKAGES)
    assert sorted(name for name in specs if name not in locked) == ["bitsandbytes"]
    assert {name: [specs[name]] for name in specs if name in locked} == {
        name: [("==", version) for version in locked[name]]
        for name in specs
        if name in locked
    }


@pytest.fixture
def adapter_workspace(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(modal_app, "_adapter_workspace", lambda: str(workspace))
    return workspace


_TINY_RUN = {
    "use_lora": True,
    "fp16": False,
    "epochs": 1,
    "batch_size": 2,
    "gradient_accumulation_steps": 1,
    "warmup_steps": 0,
    "logging_steps": 1,
    "max_seq_length": 8,
}


def test_sft_remote_body_trains_one_step(
    tiny_causal_lm_dir, adapter_workspace, tmp_path, one_step_lora_run
):
    result = modal_app.train_sft_remote.local(
        [{"text": "hello world"}, {"text": "world hello"}],
        str(tiny_causal_lm_dir),
        _TINY_RUN,
    )

    args = one_step_lora_run(adapter_workspace, tiny_causal_lm_dir)
    assert type(args).__module__ == "trl.trainer.sft_config"
    assert (args.dataset_text_field, args.max_length) == ("text", 8)
    assert _adapter_members(result["adapter_bytes"], tmp_path / "out") == sorted(
        p.name for p in adapter_workspace.iterdir()
    )
    metrics = result["metrics"]
    assert math.isfinite(metrics.pop("train_loss"))
    assert metrics == {"train_samples": 2, "total_examples": 2, "epochs": 1}


def test_dpo_remote_body_trains_one_step(
    tiny_causal_lm_dir, adapter_workspace, tmp_path, one_step_lora_run
):
    result = modal_app.train_dpo_remote.local(
        [
            {"prompt": "hello", "chosen": "world", "rejected": "hello"},
            {"prompt": "world", "chosen": "hello", "rejected": "world"},
        ],
        str(tiny_causal_lm_dir),
        {**_TINY_RUN, "beta": 0.25},
    )

    args = one_step_lora_run(adapter_workspace, tiny_causal_lm_dir)
    assert type(args).__module__ == "trl.trainer.dpo_config"
    assert (args.beta, args.max_length) == (0.25, 8)
    assert _adapter_members(result["adapter_bytes"], tmp_path / "out") == sorted(
        p.name for p in adapter_workspace.iterdir()
    )
    metrics = result["metrics"]
    assert math.isfinite(metrics.pop("train_loss"))
    assert metrics == {
        "train_samples": 2,
        "total_pairs": 2,
        "epochs": 1,
        "beta": 0.25,
    }
    assert (
        json.loads((adapter_workspace / "adapter_config.json").read_text())["peft_type"]
        == "LORA"
    )
