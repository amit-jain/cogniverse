"""The node-id length plugin refuses collection of an over-long test id."""

import os
from pathlib import Path

from tests.fixtures.node_id_length import MAX_NODE_ID_CHARS

REPO_ROOT = Path(__file__).resolve().parents[3]

pytest_plugins = ["pytester"]

_FLAGS = ("-p", "tests.fixtures.node_id_length", "-p", "no:cacheprovider", "-q")
# "test_ids.py::test_value[" + value + "]"
_ID_OVERHEAD = len("test_ids.py::test_value[]")


def _run(pytester, monkeypatch, values: list[str], ids: list[str] | None = None):
    pytester.makepyfile(
        test_ids=(
            "import pytest\n\n"
            f"@pytest.mark.parametrize('value', {values!r}, ids={ids!r})\n"
            "def test_value(value):\n"
            "    assert value\n"
        )
    )
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(filter(None, [str(REPO_ROOT), os.environ.get("PYTHONPATH")])),
    )
    return pytester.runpytest_subprocess(*_FLAGS)


def test_ids_at_the_limit_are_collected_and_run(pytester, monkeypatch):
    at_limit = "a" * (MAX_NODE_ID_CHARS - _ID_OVERHEAD)
    result = _run(pytester, monkeypatch, [at_limit, "b"])
    result.assert_outcomes(passed=2)


def test_one_character_over_the_limit_refuses_the_session(pytester, monkeypatch):
    over = "a" * (MAX_NODE_ID_CHARS - _ID_OVERHEAD + 1)
    result = _run(pytester, monkeypatch, [over, "b"])

    assert result.ret == 4
    assert result.errlines[:2] == [
        "ERROR: 1 test node ids are longer than 512 characters; give their "
        "parametrize values short ids=:",
        f"  test_ids.py::test_value[{'a' * 136}... (513 chars)",
    ]
    assert result.outlines[-1].startswith("no tests ran in ")


def test_data_parameters_with_short_ids_are_collected_and_run(pytester, monkeypatch):
    payload = "UklGR" * 20_000
    refused = _run(pytester, monkeypatch, [payload, "b"])
    named = _run(pytester, monkeypatch, [payload, "b"], ids=["wav", "short"])

    assert refused.ret == 4
    assert refused.errlines[1] == (
        f"  test_ids.py::test_value[{payload[:136]}... ({_ID_OVERHEAD + len(payload)} chars)"
    )
    named.assert_outcomes(passed=2)


def test_the_test_session_loads_the_plugin(request):
    assert request.config.pluginmanager.has_plugin("tests.fixtures.node_id_length")
