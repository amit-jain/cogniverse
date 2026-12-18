"""The trainer image an argo.optimization.gpuRun step runs carries the
runtime's optimization CLI and the finetuning trainer at their locked
versions on the base image's ROCm torch, sees the host GPU, and trains a
router adapter on it."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tomllib
from importlib.metadata import entry_points
from pathlib import Path

import pytest
from cogniverse_cli.images import build_images

from cogniverse_runtime.optimization_cli import build_parser

pytestmark = [
    pytest.mark.integration,
    pytest.mark.requires_docker,
    pytest.mark.local_only,
]

REPO_ROOT = Path(__file__).resolve().parents[3]
CHART = REPO_ROOT / "charts" / "cogniverse"
DOCKERFILE = REPO_ROOT / "deploy" / "finetuning" / "Dockerfile"
LOCKED = ["transformers", "peft", "gliclass", "accelerate", "numpy"]
ENTRY_POINT_GROUPS = [
    "cogniverse.telemetry.providers",
    "cogniverse.adapter.stores",
    "cogniverse.config.stores",
]
# ROCm device nodes the host's render (992) and video (44) groups own.
GPU_ARGS = ["--device", "/dev/kfd", "--device", "/dev/dri"]
GPU_GROUPS = ["--group-add", "44", "--group-add", "992"]


@pytest.fixture(scope="module")
def trainer_image() -> str:
    (tag,) = build_images(
        REPO_ROOT,
        torch_backend="rocm",
        values_files=[CHART / "values.k3s.yaml", CHART / "values.rocm.yaml"],
        families=frozenset({"finetuning"}),
    )
    return tag


def _run(image: str, script: str, *extra: str) -> dict:
    completed = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--label",
            f"cogniverse-test-owner-pid={os.getpid()}",
            *extra,
            image,
            "python",
            "-c",
            script,
        ],
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    return json.loads(completed.stdout.strip().splitlines()[-1])


def _locked_version(name: str) -> str:
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text())
    (version,) = {
        package["version"]
        for package in lock["package"]
        if package["name"] == name and "+" not in package["version"]
    }
    return version


def _base_torch() -> re.Pattern:
    """The torch the Dockerfile's ROCm base ships, from its tag
    (rocm<X>_..._pytorch_release_<Y>)."""
    base = re.search(r"^ARG ROCM_BASE=(\S+)$", DOCKERFILE.read_text(), re.M)[1]
    rocm = re.search(r":rocm([\d.]+)_", base)[1]
    torch = re.search(r"_pytorch_release_([\d.]+)$", base)[1]
    return re.compile(rf"{re.escape(torch)}\+rocm{re.escape(rocm)}(\.git[0-9a-f]+)?")


def test_the_image_carries_the_locked_trainer_on_the_base_images_rocm_torch(
    trainer_image,
):
    report = _run(
        trainer_image,
        f"""
import json, torch
from importlib.metadata import entry_points, version
from cogniverse_runtime.optimization_cli import build_parser
modes = next(a.choices for a in build_parser()._actions if a.dest == "mode")
print(json.dumps({{
    "torch": torch.__version__,
    "hip": torch.version.hip is not None,
    "versions": {{n: version(n) for n in {LOCKED!r}}},
    "entry_points": {{g: sorted(e.name for e in entry_points(group=g)) for g in {ENTRY_POINT_GROUPS!r}}},
    "modes": list(modes),
}}))
""",
    )

    assert _base_torch().fullmatch(report["torch"]), report["torch"]
    assert report["hip"] is True
    assert report["versions"] == {name: _locked_version(name) for name in LOCKED}
    assert report["entry_points"] == {
        group: sorted(e.name for e in entry_points(group=group))
        for group in ENTRY_POINT_GROUPS
    }
    assert report["modes"] == next(
        list(a.choices) for a in build_parser()._actions if a.dest == "mode"
    )


def test_the_image_trains_a_router_adapter_on_the_gpu(trainer_image):
    report = _run(
        trainer_image,
        """
import asyncio, json
from pathlib import Path
from cogniverse_finetuning.dataset.router_dataset import RouterExample
from cogniverse_finetuning.training.classifier_trainer import (
    ClassifierFinetuner, RouterLabels,
)
from tests.utils.tiny_gliclass import tiny_gliclass

labels = RouterLabels(
    instruction="Which collection should be searched to find what this search is looking for?",
    criteria={
        "video": "Videos: recordings with motion over time, showing actions and events",
        "image": "Photos and images: single still pictures",
        "audio": "Audio: sound recordings, music and speech, with no pictures",
        "document": "Documents: PDFs and scanned pages such as forms and reports",
    },
)
words = ["man", "lifting", "yellow", "people", "shoveling", "music", "speech",
         "forms", "reports", "tables", "photos", "pictures"]

def examples(n, group):
    return [
        RouterExample(
            query=f"{words[i % 12]} {words[(i * 5 + 3) % 12]}", label="video",
            source="generated", group=f"{group}{i}", style="phrase",
            origin=f"item:{group}{i}",
        )
        for i in range(n)
    ]

base = str(tiny_gliclass(Path("/tmp/base")))
held = ["man lifting", "people shoveling", "yellow photos"]
before = [max(p, key=p.get) for p in ClassifierFinetuner.predict(base, None, held, labels, "cuda")]
finetuner = ClassifierFinetuner(base_model=base, output_dir="/tmp/out")
result = asyncio.run(finetuner.train(
    examples(24, "g"), labels,
    {"epochs": 6, "batch_size": 8, "learning_rate": 5e-3, "head_learning_rate": 5e-3,
     "lora_r": 4, "lora_alpha": 8, "lora_dropout": 0.0, "seed": 13, "device": "cuda"},
    examples(3, "v"),
))
after = [max(p, key=p.get) for p in ClassifierFinetuner.predict(base, result["adapter_path"], held, labels, "cuda")]
config = json.loads((Path(base) / "config.json").read_text())
print(json.dumps({
    "before": before,
    "after": after,
    "devices": sorted({str(p.device) for p in finetuner._model.parameters()}),
    "wrapped_linears": result["metrics"]["wrapped_linears"],
    "layers": config["encoder_config"]["num_hidden_layers"],
}))
""",
        *GPU_ARGS,
        *GPU_GROUPS,
        "-v",
        f"{REPO_ROOT / 'tests'}:/app/tests:ro",
        "-e",
        "PYTHONPATH=/app",
    )

    assert (report["before"], report["after"]) == (
        ["image", "image", "image"],
        ["video", "video", "video"],
    )
    assert report["devices"] == ["cuda:0"]
    assert report["wrapped_linears"] == 6 * report["layers"]
