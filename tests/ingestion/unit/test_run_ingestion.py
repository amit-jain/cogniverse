"""Coverage for the run_ingestion CLI script.

``scripts/run_ingestion.py`` is the documented primary ingestion CLI but had
zero tests. These exercise the content-type dispatch (``discover_content_files``)
and the early config guard that turns a missing ``BACKEND_URL`` into a clean
exit-2 message instead of a deep traceback from inside the bootstrap.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_SCRIPT = Path(__file__).parents[3] / "scripts" / "run_ingestion.py"
_spec = importlib.util.spec_from_file_location("run_ingestion", _SCRIPT)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
discover_content_files = _mod.discover_content_files


def test_video_dispatch_returns_only_video_files(tmp_path):
    for name in ("a.mp4", "b.avi", "c.txt", "d.png"):
        (tmp_path / name).touch()
    assert discover_content_files(tmp_path, "video") == [
        tmp_path / "a.mp4",
        tmp_path / "b.avi",
    ]


@pytest.mark.parametrize("content_type", ["image", "audio", "document"])
def test_batch_dispatch_returns_the_directory(tmp_path, content_type):
    assert discover_content_files(tmp_path, content_type) == [tmp_path]


def test_cli_missing_backend_url_exits_cleanly(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "BACKEND_URL"}
    proc = subprocess.run(
        [
            sys.executable,
            str(_SCRIPT),
            "--content-dir",
            str(tmp_path),
            "--content-type",
            "video",
            "--backend",
            "vespa",
            "--tenant-id",
            "t",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 2, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "Error: BACKEND_URL" in proc.stdout
    assert "Traceback" not in proc.stderr


def _profiles_run(monkeypatch, tmp_path, config, *argv) -> list[str]:
    """The profiles the CLI builds a pipeline for on ``config``."""
    built = []

    def pipeline(*, tenant_id, video_dir, schema, backend, debug):
        built.append(schema)

        async def process(files, max_concurrent):
            return None

        return SimpleNamespace(
            config=SimpleNamespace(output_dir=tmp_path, search_backend=backend),
            process_videos_concurrent=process,
        )

    monkeypatch.setattr(_mod, "build_simple_pipeline", pipeline)
    monkeypatch.setattr(
        "cogniverse_foundation.config.utils.create_default_config_manager",
        lambda: None,
    )
    monkeypatch.setattr(
        "cogniverse_foundation.config.utils.get_config",
        lambda tenant_id, config_manager: config,
    )
    (tmp_path / "a.mp4").touch()
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_ingestion", "--tenant-id", "t", "--content-dir", str(tmp_path), *argv],
    )
    assert _mod.main() == 0
    return built


_SHIPPED = json.loads((Path(__file__).parents[3] / "configs/config.json").read_text())


@pytest.mark.parametrize("content_type", ["video", "image", "audio", "document"])
def test_a_run_naming_no_profile_ingests_under_the_types_defaults(
    monkeypatch, tmp_path, content_type
):
    selection = _SHIPPED["backend"]["default_profiles"][content_type]
    assert _profiles_run(
        monkeypatch, tmp_path, _SHIPPED, "--content-type", content_type
    ) == [selection["profile"], *selection.get("beside", [])]


def test_a_named_profile_is_the_only_one_ingested(monkeypatch, tmp_path):
    assert _profiles_run(
        monkeypatch, tmp_path, _SHIPPED, "--profile", "acme_frames"
    ) == ["acme_frames"]


def test_a_type_with_no_default_profile_is_refused(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit) as refused:
        _profiles_run(monkeypatch, tmp_path, {"backend": {}}, "--content-type", "image")
    assert refused.value.code == 2
    assert capsys.readouterr().out == (
        "Error: tenant 't' has no default image profile "
        "(backend.default_profiles.image); pass --profile\n"
    )
