"""The coding agent's generated file name is a bare, safe name for the language."""

from __future__ import annotations

import pytest

from cogniverse_agents.coding_agent import validate_file_name

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


@pytest.mark.parametrize(
    ("file_name", "language"),
    [
        ("reverse.py", "python"),
        ("reverse_string-2.py", "python"),
        ("main.go", "go"),
        ("app.ts", "typescript"),
    ],
)
def test_accepts_a_bare_name_with_the_language_extension(file_name, language):
    assert validate_file_name(file_name, language) == file_name


@pytest.mark.parametrize(
    ("file_name", "language", "error"),
    [
        ("../x.py", "python", "file name '../x.py' has directory parts"),
        ("a/b.py", "python", "file name 'a/b.py' has directory parts"),
        ("a\\b.py", "python", "file name 'a\\\\b.py' has directory parts"),
        ("x..py", "python", "file name 'x..py' contains '..'"),
        ("x.sh", "python", "file name 'x.sh' must end with '.py' for python"),
        ("reverse.py", "go", "file name 'reverse.py' must end with '.go' for go"),
        ("", "python", "file name is empty"),
        (
            ".py",
            "python",
            "file name '.py' must be at most 100 letters, digits, '_', '-' or '.', "
            "not starting with '.' or '-'",
        ),
        (
            "-rf.py",
            "python",
            "file name '-rf.py' must be at most 100 letters, digits, '_', '-' or "
            "'.', not starting with '.' or '-'",
        ),
        (
            "`reverse.py`",
            "python",
            "file name '`reverse.py`' must be at most 100 letters, digits, '_', "
            "'-' or '.', not starting with '.' or '-'",
        ),
        (
            "my file.py",
            "python",
            "file name 'my file.py' must be at most 100 letters, digits, '_', '-' "
            "or '.', not starting with '.' or '-'",
        ),
        (
            "a" * 98 + ".py",
            "python",
            f"file name {'a' * 98 + '.py'!r} must be at most 100 letters, digits, "
            "'_', '-' or '.', not starting with '.' or '-'",
        ),
    ],
)
def test_refuses_unsafe_or_mismatched_names(file_name, language, error):
    with pytest.raises(ValueError) as excinfo:
        validate_file_name(file_name, language)
    assert str(excinfo.value) == error
