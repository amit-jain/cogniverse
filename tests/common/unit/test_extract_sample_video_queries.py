"""extract_sample_video_queries.py finds its inputs from its own location."""

from __future__ import annotations

import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = (
    REPO_ROOT / "data" / "testset" / "evaluation" / "extract_sample_video_queries.py"
)


def test_repo_root_is_derived_from_the_script_location_in_any_cwd(tmp_path):
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys; print(runpy.run_path(sys.argv[1])['REPO_ROOT'])",
            str(SCRIPT),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert (proc.returncode, proc.stderr) == (0, "")
    assert proc.stdout == f"{REPO_ROOT}\n"


def test_main_reads_and_writes_under_the_given_base_dir(tmp_path, monkeypatch):
    base_dir = tmp_path / "checkout"
    videos = base_dir / "data" / "testset" / "evaluation" / "sample_videos"
    queries = base_dir / "data" / "testset" / "queries"
    videos.mkdir(parents=True)
    queries.mkdir(parents=True)
    (videos / "v_-6dz6tBH77I.mp4").write_bytes(b"")
    (queries / "temporal_qa.json").write_text(
        json.dumps(
            [
                {
                    "video_name": "v_-6dz6tBH77I.mp4",
                    "Q": "What happens after the man lifts the barbell?",
                    "A": "He drops it.",
                },
                {"video_name": "v_unrelated.mp4", "Q": "Ignored?", "A": "Yes."},
            ]
        )
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    runpy.run_path(str(SCRIPT))["main"](base_dir)

    written = base_dir / "data/testset/evaluation/sample_videos_retrieval_queries.json"
    assert json.loads(written.read_text()) == [
        {
            "query": "What happens after the man lifts the barbell?",
            "expected_videos": ["v_-6dz6tBH77I"],
            "ground_truth": "He drops it.",
            "query_type": "question",
            "source": "temporal_qa.json",
        }
    ]
    assert sorted(p.name for p in elsewhere.iterdir()) == []
