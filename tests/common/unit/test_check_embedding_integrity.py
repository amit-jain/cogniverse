"""scripts/check_embedding_integrity.py over golden ``vespa visit`` exports.

The fixtures in ``tests/fixtures/embedding_integrity`` are documents of the
shipped ``code_lateon_mv`` (multi-vector ``token{}`` blocks) and
``audio_embeddinggemma2`` (one dense vector) schemas under a tenant suffix, so
every declared dimension the script compares against comes from
``configs/schemas``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "check_embedding_integrity.py"
FIXTURES = Path("tests") / "fixtures" / "embedding_integrity"
CODE = "id:code:code_lateon_mv_acme_prod::"


def _run(export, cwd=REPO_ROOT, *extra):
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), str(export), *extra],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _declared(schema_file: str) -> dict:
    schema = json.loads((REPO_ROOT / "configs" / "schemas" / schema_file).read_text())
    return {
        field["name"]: field["type"]
        for field in schema["document"]["fields"]
        if field["type"].startswith("tensor")
    }


def test_fixtures_are_built_on_the_shipped_schema_dimensions():
    assert _declared("code_lateon_mv_schema.json") == {
        "embedding": "tensor<bfloat16>(token{}, v[48])",
        "embedding_binary": "tensor<int8>(token{}, v[6])",
    }
    assert _declared("audio_embeddinggemma2_schema.json") == {
        "acoustic_embedding": "tensor<float>(v[768])",
    }


def test_clean_export_passes():
    assert _run(FIXTURES / "clean.jsonl") == (
        0,
        f"PASS {FIXTURES / 'clean.jsonl'}: 2 documents, 6 vectors checked\n",
        "",
    )


def test_a_vector_shorter_than_the_declared_dimension_fails():
    assert _run(FIXTURES / "wrong_dimension.jsonl") == (
        1,
        f"FAIL {FIXTURES / 'wrong_dimension.jsonl'}: 1 of 2 documents failed\n"
        f"{CODE}router-module embedding[0] has 47 values, schema declares 48\n",
        "",
    )


def test_a_dense_vector_of_the_wrong_dimension_fails():
    assert _run(FIXTURES / "dense_wrong_dimension.jsonl") == (
        1,
        f"FAIL {FIXTURES / 'dense_wrong_dimension.jsonl'}: 1 of 1 documents failed\n"
        "id:audio:audio_embeddinggemma2_acme_prod::podcast-intro acoustic_embedding "
        "has 767 values, schema declares 768\n",
        "",
    )


def test_nan_and_infinite_values_fail():
    assert _run(FIXTURES / "non_finite.jsonl") == (
        1,
        f"FAIL {FIXTURES / 'non_finite.jsonl'}: 2 of 2 documents failed\n"
        f"{CODE}auth-module embedding[1] holds non-finite values\n"
        f"{CODE}router-module embedding[0] holds non-finite values\n",
        "",
    )


def test_an_all_zero_vector_fails():
    assert _run(FIXTURES / "all_zero.jsonl") == (
        1,
        f"FAIL {FIXTURES / 'all_zero.jsonl'}: 1 of 2 documents failed\n"
        f"{CODE}auth-module embedding[0] is all zeros\n",
        "",
    )


def test_schemas_resolve_from_the_script_location_in_any_cwd(tmp_path):
    export = REPO_ROOT / FIXTURES / "wrong_dimension.jsonl"

    assert _run(export, tmp_path) == (
        1,
        f"FAIL {export}: 1 of 2 documents failed\n"
        f"{CODE}router-module embedding[0] has 47 values, schema declares 48\n",
        "",
    )


def test_a_document_type_no_schema_declares_cannot_be_checked(tmp_path):
    export = tmp_path / "unknown.jsonl"
    export.write_text(
        json.dumps({"id": "id:x:video_frame::f1", "fields": {"embedding": [1.0]}})
        + "\n"
    )

    assert _run(export) == (
        2,
        "",
        f"ERROR {export}:1: document type video_frame matches no schema in "
        f"{REPO_ROOT / 'configs' / 'schemas'}\n",
    )


def test_an_export_with_no_vectors_cannot_pass(tmp_path):
    export = tmp_path / "empty.jsonl"
    export.write_text("")

    assert _run(export) == (2, "", f"ERROR {export}: no embedding vectors found\n")


def test_a_line_that_is_not_json_cannot_be_checked(tmp_path):
    export = tmp_path / "stderr_mixed_in.jsonl"
    export.write_text(
        (REPO_ROOT / FIXTURES / "clean.jsonl").read_text() + "Error: visiting failed\n"
    )

    assert _run(export) == (2, "", f"ERROR {export}:3: not a JSON document\n")


def _analyze(tmp_path, fixture: str):
    """Run analyze_vespa_embeddings.sh over two slices.

    The ``vespa`` CLI is not installed on this host or in CI, so a stand-in on
    PATH answers ``vespa visit``: slice 0 prints the fixture, slice 1 nothing.
    It records each argv so the selection the script sends is pinned too.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "vespa_calls"
    vespa = bin_dir / "vespa"
    vespa.write_text(
        "#!/bin/bash\n"
        f'echo "$*" >> "{calls}"\n'
        f'[[ "$*" == *"--slice-id 0"* ]] && cat "{REPO_ROOT / FIXTURES / fixture}"\n'
        "exit 0\n"
    )
    vespa.chmod(0o755)
    work = tmp_path / "work"
    work.mkdir()
    proc = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "scripts" / "analyze_vespa_embeddings.sh"),
            "code_lateon_mv_acme_prod",
            "2",
        ],
        cwd=work,
        env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    return proc, calls.read_text().splitlines()


def test_analyze_script_fails_with_the_checker_on_a_bad_export(tmp_path):
    proc, calls = _analyze(tmp_path, "wrong_dimension.jsonl")

    assert calls == [
        "visit -t local --slices 2 --slice-id 0 --selection code_lateon_mv_acme_prod",
        "visit -t local --slices 2 --slice-id 1 --selection code_lateon_mv_acme_prod",
    ]
    assert proc.returncode == 1
    assert proc.stdout.splitlines()[-2:] == [
        "FAIL outputs/exports/vespa_slices/all_documents.jsonl: 1 of 2 documents failed",
        f"{CODE}router-module embedding[0] has 47 values, schema declares 48",
    ]


def test_analyze_script_passes_with_the_checker_on_a_clean_export(tmp_path):
    proc, _ = _analyze(tmp_path, "clean.jsonl")

    assert proc.returncode == 0
    assert proc.stdout.splitlines()[-1] == (
        "PASS outputs/exports/vespa_slices/all_documents.jsonl: "
        "2 documents, 6 vectors checked"
    )


def test_a_missing_export_cannot_be_checked(tmp_path):
    export = tmp_path / "never_written.jsonl"

    assert _run(export) == (
        2,
        "",
        f"ERROR [Errno 2] No such file or directory: '{export}'\n",
    )
