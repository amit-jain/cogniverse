"""The tests of DenseOn, LateOn and LateOn-Code are collected only where each
is enabled."""

import os
import re
from pathlib import Path

import pytest

from tests.fixtures.chart_models import OPT_IN_TEXT_MODELS
from tests.fixtures.colpali_opt_in import host_values_files, service_enabled
from tests.fixtures.text_models_opt_in import FIXTURE_SERVICES

REPO_ROOT = Path(__file__).resolve().parents[3]
TESTS = REPO_ROOT / "tests"

pytest_plugins = ["pytester"]

SAMPLE = """
import pytest


@pytest.fixture
def pylate_server():
    return "http://late"


@pytest.fixture
def corpus(pylate_server):
    return [pylate_server]


@pytest.fixture
def served_code_colbert():
    return "http://code"


@pytest.mark.requires_inference("denseon")
def test_denseon_itself():
    pass


@pytest.mark.requires_inference("vllm_asr")
def test_a_shipped_service():
    pass


def test_through_a_fixture_of_a_fixture(corpus):
    pass


def test_the_code_encoder(served_code_colbert):
    pass


def test_shared_behaviour():
    pass
"""


def _run(pytester, monkeypatch, *flags):
    pytester.makepyfile(test_sample=SAMPLE)
    pytester.makeini("[pytest]\nmarkers =\n    requires_inference(service): needs it\n")
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(filter(None, [str(REPO_ROOT), os.environ.get("PYTHONPATH")])),
    )
    monkeypatch.setenv("COGNIVERSE_TORCH_BACKEND", "rocm")
    result = pytester.runpytest_subprocess(
        "-p",
        "tests.fixtures.text_models_opt_in",
        "-p",
        "no:cacheprovider",
        "--strict-markers",
        "-v",
        *flags,
    )
    ran = [
        line.split("::")[1].split()[0]
        for line in result.outlines
        if line.startswith("test_sample.py::")
    ]
    return result.parseoutcomes(), ran


ALWAYS = ["test_a_shipped_service", "test_shared_behaviour"]


@pytest.mark.parametrize(
    ("named", "also"),
    [
        ((), []),
        (("denseon",), ["test_denseon_itself"]),
        (("colbert_pylate",), ["test_through_a_fixture_of_a_fixture"]),
        (("code_colbert_pylate",), ["test_the_code_encoder"]),
        (
            ("denseon", "colbert_pylate"),
            ["test_denseon_itself", "test_through_a_fixture_of_a_fixture"],
        ),
    ],
    ids=["none", "denseon", "lateon", "lateon-code", "two"],
)
def test_only_the_named_services_tests_run(pytester, monkeypatch, named, also):
    flags = [flag for name in named for flag in ("--text-model", name)]

    outcomes, ran = _run(pytester, monkeypatch, *flags)

    assert sorted(ran) == sorted(ALWAYS + also)
    deselected = 3 - len(also)
    assert outcomes == {"passed": len(ran), "deselected": deselected}


@pytest.mark.parametrize("device", ["cpu", "cuda", "rocm"])
def test_no_shipped_overlay_enables_an_opt_in_text_model(monkeypatch, device):
    monkeypatch.setenv("COGNIVERSE_TORCH_BACKEND", device)

    assert {
        name: service_enabled(name, host_values_files()) for name in OPT_IN_TEXT_MODELS
    } == dict.fromkeys(OPT_IN_TEXT_MODELS, False)


def undeclared_services(source: str) -> list[str]:
    """The opt-in services ``source`` resolves by name without naming them in a
    ``requires_inference`` marker."""
    resolved = set(re.findall(r'\.resolve\(\s*"(\w+)"', source))
    declared = set(re.findall(r'requires_inference\(\s*"(\w+)"', source))
    return sorted((resolved & set(OPT_IN_TEXT_MODELS)) - declared)


def test_the_check_names_a_service_resolved_without_its_marker():
    marker = 'pytestmark = pytest.mark.requires_inference("denseon")\n'
    resolve = 'url = remote_inference.resolve("denseon").base_url\n'

    assert undeclared_services(resolve) == ["denseon"]
    assert undeclared_services(marker + resolve) == []
    assert undeclared_services('remote_inference.resolve("vllm_asr")') == []


def test_every_test_module_declares_the_opt_in_services_it_resolves():
    """The shared fixtures resolve two themselves and are tracked by name; the
    resolver's own tests answer from stand-ins."""
    fixtures = TESTS / "fixtures" / "sidecars.py"
    assert undeclared_services(fixtures.read_text()) == sorted(
        FIXTURE_SERVICES.values()
    )

    assert {
        str(path.relative_to(TESTS)): undeclared
        for path in sorted(TESTS.rglob("test_*.py"))
        if path != Path(__file__)
        and path.name != "test_no_local_model_servers.py"
        and path.parent != fixtures.parent
        if (undeclared := undeclared_services(path.read_text()))
    } == {}


def test_the_session_loads_the_plugin(request):
    assert request.config.pluginmanager.hasplugin("tests.fixtures.text_models_opt_in")
