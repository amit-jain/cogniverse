"""Every test or script path the repository's own tooling names exists.

``pytest.ini``'s ``testpaths``, and the paths ``pytest`` and ``python`` are
pointed at in the Makefile and ``scripts/*.sh``, are only read when someone
runs them; a moved or deleted target fails then, far from the change that
moved it.
"""

from __future__ import annotations

import configparser
import re
import shlex
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

REPO_ROOT = Path(__file__).resolve().parents[3]

# pytest options whose value is the next argument rather than ``--opt=value``.
_VALUED_OPTIONS = {"-m", "-k", "-p", "-c", "-o", "--rootdir", "--ignore", "--deselect"}
_COMMAND_END = re.compile(r"\s*(?:;|&&|\|\||\||\n)\s*")
_PYTHON_SCRIPT = re.compile(r"^python3?$")
_PATH = re.compile(r"^[A-Za-z0-9_.][A-Za-z0-9_./-]*$")


def missing_testpaths(ini_text: str, root: Path) -> list[str]:
    parser = configparser.ConfigParser()
    parser.read_string(ini_text)
    entries = parser.get("pytest", "testpaths", fallback="").split()
    return [entry for entry in entries if not (root / entry).exists()]


def _path_like(token: str) -> bool:
    return bool(_PATH.match(token)) and ("/" in token or token.endswith(".py"))


def invoked_paths(text: str) -> list[str]:
    """Paths given to ``pytest`` (including ``python -m pytest``) and scripts
    given to ``python``, in order of appearance."""
    paths = []
    joined = text.replace("\\\n", " ")
    for command in _COMMAND_END.split(joined):
        try:
            tokens = shlex.split(command, comments=True)
        except ValueError:
            tokens = command.split()
        for index, token in enumerate(tokens):
            rest = tokens[index + 1 :]
            if token == "pytest" or token.endswith("/pytest"):
                skip_next = False
                for arg in rest:
                    if skip_next:
                        skip_next = False
                    elif arg.startswith("-"):
                        skip_next = arg in _VALUED_OPTIONS
                    elif _path_like(arg):
                        paths.append(arg)
                break
            if _PYTHON_SCRIPT.match(token) and rest and _path_like(rest[0]):
                paths.append(rest[0])
                break
    return paths


def missing_invoked_paths(text: str, root: Path) -> list[str]:
    return [path for path in invoked_paths(text) if not (root / path).exists()]


def test_testpaths_detector_names_a_missing_entry(tmp_path):
    (tmp_path / "tests").mkdir()

    assert missing_testpaths(
        "[pytest]\ntestpaths = src/gone/tests tests\n", tmp_path
    ) == ["src/gone/tests"]


def test_invocation_detector_names_each_missing_path(tmp_path):
    (tmp_path / "tests" / "here").mkdir(parents=True)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "here.py").write_text("")
    makefile = (
        "check:\n"
        "\tuv run python -m pytest tests/here tests/gone -m unit \\\n"
        "\t\t--cov=libs --ignore tests/ignored_dir --tb=long\n"
        "\tpython scripts/gone.py --flag && uv run python scripts/here.py\n"
        '\tuv run python "$$SCRIPT_DIR/runtime.py" # computed, not checked\n'
        "\tpytest -k tests/not_a_path tests/also_gone\n"
        "\tcommand -v python3 >/dev/null 2>&1 || exit 1\n"
    )

    assert invoked_paths(makefile) == [
        "tests/here",
        "tests/gone",
        "scripts/gone.py",
        "scripts/here.py",
        "tests/also_gone",
    ]
    assert missing_invoked_paths(makefile, tmp_path) == [
        "tests/gone",
        "scripts/gone.py",
        "tests/also_gone",
    ]


def test_pytest_ini_testpaths_exist():
    ini = (REPO_ROOT / "pytest.ini").read_text()

    assert missing_testpaths(ini, REPO_ROOT) == []
    parser = configparser.ConfigParser()
    parser.read_string(ini)
    assert parser.get("pytest", "testpaths").split() == ["tests"]


def test_makefile_and_shell_script_invocations_exist():
    sources = [REPO_ROOT / "Makefile", *sorted((REPO_ROOT / "scripts").glob("*.sh"))]
    missing = {
        str(source.relative_to(REPO_ROOT)): found
        for source in sources
        if (found := missing_invoked_paths(source.read_text(), REPO_ROOT))
    }

    assert missing == {}
