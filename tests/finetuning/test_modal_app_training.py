"""The Modal training functions build the trl trainers the lockfile pins.

The function bodies run in-process through ``Function.local()``; nothing is
deployed. The image must install the same trl the bodies are written against.
"""

import io
import json
import math
import re
import tarfile
from pathlib import Path

import pytest

from cogniverse_finetuning.training import modal_app

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _locked_version(package: str) -> str:
    lock = (_REPO_ROOT / "uv.lock").read_text()
    match = re.search(
        rf'^\[\[package\]\]\nname = "{package}"\nversion = "([^"]+)"', lock, re.M
    )
    return match.group(1)


def _adapter_members(adapter_bytes: bytes, extract_to: Path) -> list[str]:
    with tarfile.open(fileobj=io.BytesIO(adapter_bytes), mode="r:gz") as tar:
        tar.extractall(extract_to, filter="data")
    return sorted(p.name for p in (extract_to / "adapter").iterdir())


def test_image_pins_trl_to_the_locked_version():
    trl_specs = [p for p in modal_app.IMAGE_PACKAGES if p.startswith("trl")]
    assert trl_specs == [f"trl=={_locked_version('trl')}"]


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
    assert metrics == {"total_examples": 2, "epochs": 1}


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
    assert metrics == {"total_pairs": 2, "epochs": 1, "beta": 0.25}
    assert (
        json.loads((adapter_workspace / "adapter_config.json").read_text())["peft_type"]
        == "LORA"
    )
