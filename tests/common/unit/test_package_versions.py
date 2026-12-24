"""A package that names its version names the installed one."""

import importlib
from importlib.metadata import version

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


@pytest.mark.parametrize(
    "package", ["evaluation", "finetuning", "foundation", "messaging", "sdk"]
)
def test_version_attribute_is_the_installed_distributions(package):
    module = importlib.import_module(f"cogniverse_{package}")

    assert module.__version__ == version(f"cogniverse-{package}")
