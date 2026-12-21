"""ColPali is an opt-in: only its own tests and the shipped profile definitions
name its profiles."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from tests.fixtures.colpali_opt_in import COLPALI_PROFILES
from tests.utils.colpali_references import (
    code_references,
    references,
    selected_profiles,
    unmarked_references,
)

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

ROOT = Path(__file__).resolve().parents[3]

# Unmarked test files that keep a name, and why.
RECORDED = {
    "tests/agents/integration/test_answer_prompt_budget_real.py": (
        "Reads search hits recorded from the cluster while ColPali indexed it"
    ),
    "tests/common/unit/test_schema_reference_guard.py": (
        "Declares the schema names other test files use"
    ),
    "tests/utils/vespa_test_helpers.py": (
        "Holds a Vespa answer recorded from the cluster's ColPali photo schema"
    ),
}
# Everything a deploy, an operator or a user runs from the repository.
SHIPPED_CODE = {
    ".github/workflows": ("*.yml",),
    "clients/web/src": ("*.ts", "*.tsx"),
    "clients/web/tests": ("*.ts", "*.tsx"),
    "scripts": ("*.py", "*.sh"),
    "workflows": ("*.yaml",),
}


def _files(folder: str, *patterns: str) -> list[Path]:
    files = sorted(
        path for pattern in patterns for path in (ROOT / folder).rglob(pattern)
    )
    assert files != [], f"{folder} holds no {patterns}"
    return files


def _naming(files: list[Path], find) -> dict[str, list[tuple[int, str]]]:
    return {
        path.relative_to(ROOT).as_posix(): found
        for path in files
        if (found := find(path.read_text(encoding="utf-8"), COLPALI_PROFILES))
    }


def test_only_colpalis_own_tests_name_its_profiles():
    """A file listed above that no longer names one has to leave the list."""
    assert sorted(_naming(_files("tests", "*.py"), unmarked_references)) == sorted(
        RECORDED
    )


@pytest.mark.parametrize("folder", sorted(SHIPPED_CODE))
def test_no_workflow_script_or_client_names_a_colpali_profile(folder):
    assert _naming(_files(folder, *SHIPPED_CODE[folder]), references) == {}


def test_no_library_code_names_a_colpali_profile():
    assert _naming(_files("libs", "*.py"), code_references) == {}


@pytest.mark.parametrize(
    "path",
    [
        "configs/config.json",
        "configs/examples/config.example.json",
        *sorted(
            path.relative_to(ROOT).as_posix()
            for path in (ROOT / "charts/cogniverse").glob("values*.yaml")
        ),
    ],
)
def test_no_shipped_configuration_selects_a_colpali_profile(path):
    text = (ROOT / path).read_text(encoding="utf-8")
    values = json.loads(text) if path.endswith(".json") else yaml.safe_load(text)
    assert [
        value
        for value in selected_profiles(values)
        if references(value, COLPALI_PROFILES)
    ] == []


NAMES = {"old_frames", "old_photos"}


def test_a_name_outside_a_marked_test_is_found_with_its_line():
    source = """\
import pytest

PROFILE = "old_frames"


def test_plain():
    assert deploy("old_photos_acme_acme")


@pytest.mark.slow
class TestPlain:
    schema = "old_frames"
"""
    assert unmarked_references(source, NAMES) == [
        (3, "old_frames"),
        (7, "old_photos"),
        (12, "old_frames"),
    ]


@pytest.mark.parametrize(
    "marked",
    [
        '@pytest.mark.colpali\ndef test_it():\n    use("old_frames")\n',
        '@pytest.mark.colpali\nasync def test_it():\n    use("old_frames")\n',
        "@pytest.mark.colpali\n"
        '@pytest.mark.parametrize("name", ["old_frames"])\n'
        "def test_it(name):\n    use(name)\n",
        '@pytest.mark.colpali\nclass TestIt:\n    schema = "old_frames"\n',
        "class TestIt:\n    pytestmark = pytest.mark.colpali\n"
        '    schema = "old_frames"\n',
        'pytestmark = pytest.mark.colpali\nPROFILE = "old_frames"\n',
        "pytestmark = [pytest.mark.slow, pytest.mark.colpali]\n"
        'PROFILE = "old_frames"\n',
        'CASES = [pytest.param("old_frames", marks=pytest.mark.colpali)]\n',
        "CASES = [\n    pytest.param(\n"
        '        "old_frames",\n'
        "        marks=[pytest.mark.slow, pytest.mark.colpali],\n    )\n]\n",
    ],
    ids=[
        "function",
        "async function",
        "parametrized function",
        "class",
        "class pytestmark",
        "module pytestmark",
        "module pytestmark list",
        "param",
        "param with marks",
    ],
)
def test_a_name_inside_a_marked_test_is_not_reported(marked):
    assert unmarked_references(marked, NAMES) == []
    assert unmarked_references(marked.replace("mark.colpali", "mark.gpu"), NAMES) == [
        (1 + marked[: marked.index("old_frames")].count("\n"), "old_frames")
    ]


def test_a_marked_case_does_not_cover_the_rest_of_its_test():
    source = """\
@pytest.mark.parametrize(
    "name",
    [
        "old_photos",
        pytest.param("old_frames", marks=pytest.mark.colpali),
    ],
)
def test_it(name):
    assert name != "old_frames"
"""
    assert unmarked_references(source, NAMES) == [
        (4, "old_photos"),
        (9, "old_frames"),
    ]


def test_library_strings_are_read_and_prose_is_not():
    source = '''\
"""Deploys old_frames."""


# old_frames was here
def run(profile="old_frames"):
    """Run, for example, old_photos."""
    return {"example": f"{profile}/old_photos"}
'''
    assert code_references(source, NAMES) == [(5, "old_frames"), (7, "old_photos")]


def test_a_configuration_selects_what_it_does_not_define():
    config = {
        "active_video_profile": "old_frames",
        "backend": {
            "profiles": {"old_photos": {"description": "old_photos"}},
            "default_profiles": {"image": {"profile": "new", "beside": ["old_photos"]}},
        },
    }
    assert list(selected_profiles(config)) == ["old_frames", "new", "old_photos"]
