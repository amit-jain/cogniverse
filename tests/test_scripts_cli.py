"""Coverage for repo CLI scripts.

The Vespa/Phoenix management CLIs are service wrappers, so they get a
``--help`` smoke test that proves the entry point imports and its argparse is
valid without needing a live backend. Scripts whose ``main()`` takes injectable
boundaries (config manager, subprocess, requests, tracker) additionally get
in-process tests with those boundaries stubbed.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import logging
import os
import re
import signal
import socket
import subprocess
import sys
import types
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

_SCRIPTS = Path(__file__).parent.parent / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(("colpali", "opt_in"), [(False, []), (True, ["--colpali"])])
def test_ci_local_builds_verbose_long_traceback_command(colpali, opt_in):
    ci_local = _load("ci_local")

    assert ci_local.build_argv(
        {
            "paths": ["tests/runtime/unit"],
            "ignores": [],
            "marker": "unit",
            "colpali": colpali,
        }
    ) == [
        "uv",
        "run",
        "python",
        "-m",
        "pytest",
        "tests/runtime/unit",
        "-m",
        "unit",
        *opt_in,
        "-v",
        "-p",
        "no:cacheprovider",
        "--tb=long",
    ]


def test_ci_local_runs_every_module_named_on_the_command_line(monkeypatch, capsys):
    ci_local = _load("ci_local")
    # ColPali's jobs run tests of both packages.
    modules = ["agents", "colpali", "runtime"]
    wanted = [s for s in ci_local.discover() if s["module"] in modules]
    assert sorted({s["module"] for s in wanted}) == modules

    monkeypatch.setattr(
        sys, "argv", ["ci_local", "-m", "agents", "-m", "runtime", "--list"]
    )
    assert ci_local.main() == 0

    printed = capsys.readouterr().out.strip().splitlines()
    assert printed == [ci_local.command_line(s) for s in wanted]


def test_ci_local_names_every_unknown_module_it_refuses(monkeypatch, capsys):
    ci_local = _load("ci_local")
    monkeypatch.setattr(
        sys, "argv", ["ci_local", "-m", "agents", "-m", "no_such_module", "--list"]
    )
    assert ci_local.main() == 1
    assert (
        capsys.readouterr().out.strip() == "No CI selections found for no_such_module."
    )


_FINETUNING_SELECTIONS = [
    {
        "module": "finetuning",
        "paths": ["tests/finetuning"],
        "ignores": ["tests/finetuning/integration"],
        "marker": "unit or not integration",
        "env": {
            "CARGO_NET_RETRY": "10",
            "CARGO_HTTP_MULTIPLEXING": "false",
            "COVERAGE_FILE": ".coverage",
        },
        "colpali": False,
        "unit": True,
    },
    {
        "module": "finetuning",
        "paths": ["tests/finetuning/integration"],
        "ignores": [],
        "marker": "integration and ci_fast and not requires_lm",
        "env": {
            "CARGO_NET_RETRY": "10",
            "CARGO_HTTP_MULTIPLEXING": "false",
        },
        "colpali": False,
        "unit": False,
    },
]


def test_ci_local_selects_both_finetuning_jobs():
    ci_local = _load("ci_local")
    assert [
        s for s in ci_local.discover() if s["module"] == "finetuning"
    ] == _FINETUNING_SELECTIONS


_ENV_PREFIXED_WORKFLOW = """\
name: Synth Tests
on:
  push:
jobs:
  unit-tests:
    runs-on: ubuntu-latest
    steps:
      - name: Run unit tests
        run: |
          uv pip install pytest-cov torch
          FIRST=1 SECOND=two uv run --no-sync python -m pytest tests/synth/a/ tests/synth/b/ -m "unit and not integration" \\
            --ignore=tests/synth/integration \\
            -v --tb=short \\
            --cov=libs/synth/cogniverse_synth
"""


def test_ci_local_reads_an_env_prefixed_continued_invocation(tmp_path):
    ci_local = _load("ci_local")
    (tmp_path / "synth-tests.yml").write_text(_ENV_PREFIXED_WORKFLOW)

    assert ci_local.discover(tmp_path) == [
        {
            "module": "synth",
            "paths": ["tests/synth/a", "tests/synth/b"],
            "ignores": ["tests/synth/integration"],
            "marker": "unit and not integration",
            "env": {"FIRST": "1", "SECOND": "two"},
            "colpali": False,
            "unit": True,
        }
    ]


# The runtime unit job and the platform integration step: the two CI
# selections naming tests/foundation.
_RUNTIME_UNIT_COMMAND = (
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false uv run"
    " python -m pytest tests/runtime/unit tests/admin/unit tests/foundation/unit"
    " tests/events/unit -v -p no:cacheprovider --tb=long"
)
# ColPali's unit job runs its marked tests from every package it is used in.
_COLPALI_UNIT_COMMAND = (
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false uv run"
    " python -m pytest tests/agents/unit tests/backends/unit tests/charts"
    " tests/common/unit tests/evaluation/unit tests/ingestion/unit"
    " tests/ingestion/integration/test_real_ingestion_pipeline.py"
    " tests/runtime/unit tests/synthetic/unit"
    " -m colpali --colpali -v -p no:cacheprovider --tb=long"
)
_PLATFORM_INTEGRATION_COMMAND = (
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false uv run"
    " python -m pytest tests/events/integration tests/foundation/integration"
    " -m 'not requires_lm' -v -p no:cacheprovider --tb=long"
)

# Every CI selection ci_local runs, unit and integration jobs, in
# workflow-filename order. A workflow whose pytest line or environment
# changes shows up here as a diff a human reads once.
_CI_SELECTION_COMMANDS = [
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false COVERAGE_FILE=.coverage"
    " uv run python -m pytest tests/agents/unit -m unit -v -p"
    " no:cacheprovider --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false COVERAGE_FILE=.coverage"
    " uv run python -m pytest"
    " tests/agents/integration -m ci_fast -v -p no:cacheprovider --tb=long",
    "uv run python -m pytest tests/charts -v -p no:cacheprovider --tb=long",
    "uv run python -m pytest tests/cli/unit"
    " tests/cli/integration"
    " --ignore=tests/cli/integration/test_release_scripts.py"
    " --ignore=tests/cli/integration/test_release_clean_install.py"
    " --ignore=tests/cli/integration/test_image_model_provisioning.py"
    " --ignore=tests/cli/integration/test_finetuning_image.py"
    " -m 'not local_only' -v -p no:cacheprovider --tb=long",
    "uv run python -m pytest"
    " tests/cli/integration/test_release_scripts.py"
    " tests/cli/integration/test_release_clean_install.py"
    " tests/cli/integration/test_image_model_provisioning.py"
    " -v -p no:cacheprovider --tb=long",
    _COLPALI_UNIT_COMMAND,
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false uv run python -m pytest"
    " tests/agents/integration/test_document_agent_visual_search_vespa.py"
    " tests/agents/integration/test_image_search_vespa.py"
    " tests/agents/integration/test_image_search_vespa_ranking.py"
    " tests/backends/integration/test_colqwen_binary_maxsim_ranking.py"
    " tests/backends/integration/test_hybrid_rank_profiles.py"
    " tests/backends/integration/test_source_grouped_search.py"
    " tests/runtime/integration/test_dispatched_photo_search.py"
    " tests/runtime/integration/test_ranking_strategies_real.py"
    " -m colpali --colpali -v -p no:cacheprovider --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false uv run"
    " python -m pytest tests/common/unit -m 'unit or not integration' -v -p"
    " no:cacheprovider --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false uv run"
    " python -m pytest tests/core/unit tests/memory/unit tests/utils/test_kg_lookup.py"
    " tests/utils/test_memory_store.py tests/utils/test_backend_registry_state.py"
    " -m unit -v -p no:cacheprovider --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false uv run"
    " python -m pytest tests/memory/unit -m 'unit and ci_fast' -v -p no:cacheprovider"
    " --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false uv run"
    " python -m pytest tests/common/integration"
    " tests/core/integration/test_schema_intent_recovery.py"
    " tests/memory/integration/test_dispatcher_conversation_history_real_mem0.py"
    " tests/memory/integration/test_soft_delete_lifecycle.py -m 'integration and"
    " ci_fast and not requires_lm' -v -p no:cacheprovider --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false COVERAGE_FILE=.coverage uv run"
    " python -m pytest tests/evaluation/unit -m unit -v -p no:cacheprovider --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false COVERAGE_FILE=.coverage uv run"
    " python -m pytest tests/evaluation/integration -m 'integration and ci_fast and"
    " not requires_lm' -v -p no:cacheprovider --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false COVERAGE_FILE=.coverage"
    " uv run python -m pytest tests/finetuning"
    " --ignore=tests/finetuning/integration -m 'unit or not integration' -v -p"
    " no:cacheprovider --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false uv run"
    " python -m pytest tests/finetuning/integration -m 'integration and ci_fast and"
    " not requires_lm' -v -p no:cacheprovider --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false COVERAGE_FILE=.coverage"
    " uv run python -m pytest tests/ingestion/unit -m unit -v -p"
    " no:cacheprovider --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false COVERAGE_FILE=.coverage"
    " uv run python -m pytest tests/ingestion/integration -m"
    " 'integration and ci_fast and not requires_lm' -v -p no:cacheprovider --tb=long",
    "uv run python -m pytest tests/messaging/unit"
    " tests/messaging/integration -m 'not local_only' -v -p no:cacheprovider --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false COVERAGE_FILE=.coverage uv run"
    " python -m pytest tests/routing/unit -m unit -v -p no:cacheprovider --tb=long",
    _RUNTIME_UNIT_COMMAND,
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false"
    " uv run python -m pytest tests/runtime/integration"
    " --ignore=tests/runtime/integration/test_acp_process.py"
    " --ignore=tests/runtime/integration/test_admin_harness_keys.py"
    " --ignore=tests/runtime/integration/test_admin_organization_listing.py"
    " --ignore=tests/runtime/integration/test_ag_ui_threads.py"
    " --ignore=tests/runtime/integration/test_approval_routes.py"
    " --ignore=tests/runtime/integration/test_embedding_atlas_umap_routes.py"
    " --ignore=tests/runtime/integration/test_entity_self_consistency_review_queue.py"
    " --ignore=tests/runtime/integration/test_ingestion_worker_e2e.py"
    " --ignore=tests/runtime/integration/test_llm_annotation_job.py"
    " --ignore=tests/runtime/integration/test_openai_compat_endpoint.py"
    " --ignore=tests/runtime/integration/test_reconcile_tenant_orphans.py"
    " --ignore=tests/runtime/integration/test_runtime_startup_entrypoint.py"
    " --ignore=tests/runtime/integration/test_signature_variant_persistence.py"
    " --ignore=tests/runtime/integration/test_tenant_delete_memory_schema.py"
    " --ignore=tests/runtime/integration/test_web_agent_workspace.py"
    " --ignore=tests/runtime/integration/test_web_client_ag_ui.py"
    " --ignore=tests/runtime/integration/test_web_ops_analytics.py"
    " --ignore=tests/runtime/integration/test_web_ops_annotations.py"
    " --ignore=tests/runtime/integration/test_web_ops_approvals.py"
    " --ignore=tests/runtime/integration/test_web_ops_atlas.py"
    " --ignore=tests/runtime/integration/test_web_ops_config.py"
    " --ignore=tests/runtime/integration/test_web_ops_eval_metrics.py"
    " --ignore=tests/runtime/integration/test_web_ops_ingestion.py"
    " --ignore=tests/runtime/integration/test_web_ops_memory.py"
    " --ignore=tests/runtime/integration/test_web_ops_optimization.py"
    " --ignore=tests/runtime/integration/test_web_ops_optimization_framework.py"
    " --ignore=tests/runtime/integration/test_web_ops_profiles.py"
    " --ignore=tests/runtime/integration/test_web_ops_shell.py"
    " --ignore=tests/runtime/integration/test_web_ops_telemetry_metrics.py"
    " --ignore=tests/runtime/integration/test_web_ops_tenants.py"
    " --ignore=tests/runtime/integration/test_web_ops_workflows.py"
    " --ignore=tests/runtime/integration/test_web_search_relevance.py"
    " --ignore=tests/runtime/integration/test_web_search_session.py"
    " -m 'integration and ci_fast and not requires_lm' -v -p no:cacheprovider"
    " --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false"
    " uv run python -m pytest"
    " tests/runtime/integration/test_admin_harness_keys.py"
    " tests/runtime/integration/test_admin_organization_listing.py"
    " tests/runtime/integration/test_embedding_atlas_umap_routes.py"
    " -m 'integration and ci_fast and not requires_lm' -v -p no:cacheprovider"
    " --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false"
    " uv run python -m pytest"
    " tests/runtime/integration/test_acp_process.py"
    " tests/runtime/integration/test_approval_routes.py"
    " tests/runtime/integration/test_entity_self_consistency_review_queue.py"
    " tests/runtime/integration/test_ingestion_worker_e2e.py"
    " tests/runtime/integration/test_llm_annotation_job.py"
    " tests/runtime/integration/test_openai_compat_endpoint.py"
    " tests/runtime/integration/test_runtime_startup_entrypoint.py"
    " tests/runtime/integration/test_signature_variant_persistence.py"
    " -m 'integration and ci_fast and not requires_lm' -v -p no:cacheprovider"
    " --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false"
    " uv run python -m pytest"
    " tests/runtime/integration/test_reconcile_tenant_orphans.py"
    " tests/runtime/integration/test_tenant_delete_memory_schema.py"
    " -m 'integration and ci_fast and not requires_lm' -v -p no:cacheprovider"
    " --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false"
    " uv run python -m pytest tests/admin -m integration -v"
    " -p no:cacheprovider --tb=long",
    _PLATFORM_INTEGRATION_COMMAND,
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false uv run"
    " python -m pytest tests/runtime/integration/test_ag_ui_threads.py"
    " tests/runtime/integration/test_web_agent_workspace.py"
    " tests/runtime/integration/test_web_client_ag_ui.py"
    " tests/runtime/integration/test_web_ops_analytics.py"
    " tests/runtime/integration/test_web_ops_shell.py -m 'integration and ci_fast"
    " and not requires_lm' -v -p no:cacheprovider --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false uv run"
    " python -m pytest tests/runtime/integration/test_web_ops_config.py"
    " tests/runtime/integration/test_web_ops_optimization.py"
    " tests/runtime/integration/test_web_ops_profiles.py -m 'integration and"
    " ci_fast and not requires_lm' -v -p no:cacheprovider --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false uv run"
    " python -m pytest tests/runtime/integration/test_web_ops_annotations.py"
    " tests/runtime/integration/test_web_ops_memory.py"
    " tests/runtime/integration/test_web_ops_tenants.py"
    " tests/runtime/integration/test_web_search_session.py -m 'integration and"
    " ci_fast and not requires_lm' -v -p no:cacheprovider --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false uv run"
    " python -m pytest tests/runtime/integration/test_web_ops_atlas.py"
    " tests/runtime/integration/test_web_ops_ingestion.py"
    " tests/runtime/integration/test_web_ops_workflows.py -m 'integration and"
    " ci_fast and not requires_lm' -v -p no:cacheprovider --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false uv run"
    " python -m pytest tests/runtime/integration/test_web_ops_approvals.py"
    " tests/runtime/integration/test_web_ops_eval_metrics.py"
    " tests/runtime/integration/test_web_ops_telemetry_metrics.py"
    " tests/runtime/integration/test_web_search_relevance.py -m 'integration and"
    " ci_fast and not requires_lm' -v -p no:cacheprovider --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false uv run"
    " python -m pytest"
    " tests/runtime/integration/test_web_ops_optimization_framework.py -m"
    " 'integration and ci_fast and not requires_lm' -v -p no:cacheprovider"
    " --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false uv run"
    " python -m pytest tests/synthetic/unit -v -p no:cacheprovider --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false uv run"
    " python -m pytest tests/telemetry/unit -m 'unit or not integration' -v -p"
    " no:cacheprovider --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false uv run python -m pytest"
    " tests/telemetry/integration/test_multi_tenant_telemetry.py -m 'integration"
    " and ci_fast and not requires_lm' -v -p no:cacheprovider --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false uv run python -m pytest"
    " tests/telemetry/integration"
    " --ignore=tests/telemetry/integration/test_multi_tenant_telemetry.py -m"
    " 'integration and ci_fast and not requires_lm' -v -p no:cacheprovider"
    " --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false uv run"
    " python -m pytest tests/backends/unit -m 'unit or not integration' -v -p"
    " no:cacheprovider --tb=long",
    "CARGO_NET_RETRY=10 CARGO_HTTP_MULTIPLEXING=false uv run"
    " python -m pytest tests/backends/integration -m 'integration and ci_fast and not"
    " requires_lm' -v -p no:cacheprovider --tb=long",
]


def test_ci_local_lists_every_workflow_selection(monkeypatch, capsys):
    ci_local = _load("ci_local")
    monkeypatch.setattr(sys, "argv", ["ci_local", "--list"])
    assert ci_local.main() == 0
    assert capsys.readouterr().out.strip().splitlines() == _CI_SELECTION_COMMANDS


def test_a_test_package_selects_its_integration_step_too(monkeypatch, capsys):
    """``-m foundation`` names no workflow; it reaches the unit job and the
    platform integration step that run ``tests/foundation``."""
    ci_local = _load("ci_local")
    monkeypatch.setattr(sys, "argv", ["ci_local", "-m", "foundation", "--list"])
    assert ci_local.main() == 0
    assert capsys.readouterr().out.strip().splitlines() == [
        _RUNTIME_UNIT_COMMAND,
        _PLATFORM_INTEGRATION_COMMAND,
    ]


def test_the_unit_flag_keeps_only_unit_jobs(monkeypatch, capsys):
    ci_local = _load("ci_local")
    monkeypatch.setattr(sys, "argv", ["ci_local", "--unit", "-m", "runtime", "--list"])
    assert ci_local.main() == 0
    assert capsys.readouterr().out.strip().splitlines() == [
        _COLPALI_UNIT_COMMAND,
        _RUNTIME_UNIT_COMMAND,
    ]


def test_a_module_names_a_package_only_by_whole_path_segment():
    ci_local = _load("ci_local")
    selection = {
        "module": "runtime",
        "paths": ["tests/foundation_extra/unit", "tests/events"],
    }
    assert [
        (module, ci_local.names_module(selection, module))
        for module in ("runtime", "events", "foundation", "foundation_extra", "run")
    ] == [
        ("runtime", True),
        ("events", True),
        ("foundation", False),
        ("foundation_extra", True),
        ("run", False),
    ]


def test_ci_local_runs_a_selection_under_its_ci_environment(monkeypatch):
    ci_local = _load("ci_local")
    selection = {
        "module": "synth",
        "paths": ["tests/synth/integration"],
        "ignores": [],
        "marker": None,
        "env": {"TEST_LLM_MODEL": "google/gemma-4-e4b-it"},
        "colpali": False,
        "unit": False,
    }
    monkeypatch.setattr(ci_local, "discover", lambda: [selection])
    monkeypatch.setattr(sys, "argv", ["ci_local"])
    monkeypatch.setenv("BACKEND_PORT", "8080")
    monkeypatch.delenv("TEST_LLM_MODEL", raising=False)
    launched = []

    def record(argv, cwd, env):
        launched.append(
            (argv, cwd, env.get("TEST_LLM_MODEL"), env.get("BACKEND_PORT", "unset"))
        )
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(ci_local.subprocess, "run", record)
    assert ci_local.main() == 0
    assert launched == [
        (
            ci_local.build_argv(selection),
            ci_local.REPO,
            "google/gemma-4-e4b-it",
            "unset",
        )
    ]


@pytest.mark.parametrize("child_status", [0, 1])
def test_ci_local_runs_a_real_selection_and_reports_its_exit(
    tmp_path, monkeypatch, capsys, child_status
):
    ci_local = _load("ci_local")
    (tmp_path / ".venv").symlink_to(Path(sys.prefix), target_is_directory=True)
    workflows = tmp_path / ".github" / "workflows"
    workflows.mkdir(parents=True)
    (workflows / "synth-tests.yml").write_text(
        "on: push\n"
        "env:\n  FROM_WORKFLOW: workflow\n"
        "jobs:\n  integration-tests:\n"
        "    env:\n      FROM_JOB: job\n"
        "    steps:\n      - env:\n          FROM_STEP: step\n"
        "        run: FROM_PREFIX=prefix uv run python -m pytest "
        "tests/synth -m integration\n"
    )
    (tmp_path / "pytest.ini").write_text(
        "[pytest]\nmarkers =\n    integration: service tests\n"
    )
    child_tests = tmp_path / "tests" / "synth"
    child_tests.mkdir(parents=True)
    (child_tests / "test_environment.py").write_text(
        "import os, pytest\n"
        "@pytest.mark.integration\n"
        "def test_environment():\n"
        "    assert [os.environ.get(name) for name in "
        "('FROM_WORKFLOW', 'FROM_JOB', 'FROM_STEP', 'FROM_PREFIX', 'BACKEND_PORT')] "
        "== ['workflow', 'job', 'step', 'prefix', None]\n"
        f"    assert {child_status} == 0\n"
        "def test_outside_selection():\n"
        "    raise AssertionError('unselected test ran')\n"
    )
    discover = ci_local.discover
    monkeypatch.setattr(ci_local, "discover", lambda: discover(workflows))
    monkeypatch.setattr(ci_local, "REPO", tmp_path)
    monkeypatch.setattr(sys, "argv", ["ci_local", "-m", "synth"])
    monkeypatch.setenv("BACKEND_PORT", "8080")
    for name in ("FROM_WORKFLOW", "FROM_JOB", "FROM_STEP", "FROM_PREFIX"):
        monkeypatch.delenv(name, raising=False)

    assert ci_local.main() == child_status
    assert capsys.readouterr().out.splitlines()[-1] == (
        f"{1 - child_status}/1 selections passed"
    )


_PYTEST_TOKEN = re.compile(r"(?<![\w-])pytest(?![\w-])")
_TEST_PATH = re.compile(r"tests/[^\s\\'\"]+")


def _job_scripts(doc):
    """Every ``run`` script of every job."""
    for job in (doc.get("jobs") or {}).values():
        for step in job.get("steps") or []:
            script = step.get("run")
            if isinstance(script, str):
                yield script


def workflows_ci_local_cannot_read(workflows_dir: Path) -> list[str]:
    """Workflow files with a job that runs pytest over a test path yet yield no
    ci_local selection.

    The pytest/path detection is deliberately independent of ci_local's parser:
    a parser that cannot read an invocation must not also be what decides the
    invocation is there.
    """
    ci_local = _load("ci_local")
    covered = {s["module"] for s in ci_local.discover(workflows_dir)}
    unreadable = []
    for path in sorted(workflows_dir.glob("*-tests.yml")):
        if path.name[: -len("-tests.yml")] in covered:
            continue
        for script in _job_scripts(yaml.safe_load(path.read_text())):
            if _PYTEST_TOKEN.search(script) and _TEST_PATH.findall(script):
                unreadable.append(path.name)
                break
    return unreadable


def test_every_workflow_that_runs_pytest_yields_a_ci_local_selection():
    assert (
        workflows_ci_local_cannot_read(_SCRIPTS.parent / ".github" / "workflows") == []
    )


_UNREADABLE_WORKFLOW = """\
name: Offender Tests
on:
  push:
jobs:
  unit-tests:
    steps:
      - run: |
          PYTEST_PATHS="tests/offender/unit"
          uv run python -m pytest $PYTEST_PATHS -m unit
"""

_UNREADABLE_INTEGRATION_WORKFLOW = """\
name: Offender Integration Tests
on:
  push:
jobs:
  integration-tests:
    steps:
      - run: |
          PYTEST_PATHS="tests/offender/integration"
          uv run python -m pytest $PYTEST_PATHS -m integration
"""

_READABLE_WORKFLOW = """\
name: Readable Tests
on:
  push:
jobs:
  unit-tests:
    steps:
      - run: uv run python -m pytest tests/readable/unit -m unit
"""


def test_the_guard_names_a_workflow_whose_pytest_line_ci_local_cannot_read(tmp_path):
    (tmp_path / "offender-tests.yml").write_text(_UNREADABLE_WORKFLOW)
    (tmp_path / "offender-integration-tests.yml").write_text(
        _UNREADABLE_INTEGRATION_WORKFLOW
    )
    (tmp_path / "readable-tests.yml").write_text(_READABLE_WORKFLOW)

    assert workflows_ci_local_cannot_read(tmp_path) == [
        "offender-integration-tests.yml",
        "offender-tests.yml",
    ]


def test_test_runner_commands_never_request_short_tracebacks():
    offenders = []
    for path in sorted(_SCRIPTS.iterdir()):
        if path.suffix not in {".py", ".sh"}:
            continue
        for line_number, line in enumerate(path.read_text().splitlines(), start=1):
            if line.lstrip().startswith("#"):
                continue
            if "--tb=short" in line:
                offenders.append(f"{path.name}:{line_number}")

    assert offenders == []


_WRAPPER_CLIS = [
    "deploy_json_schema",
    "manage_datasets",
    "manage_golden_datasets",
    "manage_phoenix_data",
    "prune_config_metadata",
]


@pytest.mark.parametrize("script", _WRAPPER_CLIS)
def test_cli_help_loads(script):
    proc = subprocess.run(
        [sys.executable, str(_SCRIPTS / f"{script}.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"{script} --help failed: {proc.stderr}"
    assert "usage" in proc.stdout.lower()


_ARGPARSE_CLIS = {
    "generate_tabbed_html_report": ["[file]"],
    "run_experiments_with_visualization": [
        "--tenant-id",
        "--dataset-name",
        "--dataset-path",
        "--force-new",
        "--all-strategies",
        "--profiles",
        "--strategies",
        "--evaluator",
        "--llm-model",
        "--llm-base-url",
        "--test-multiple-strategies",
    ],
    "seed_bright_corpus": ["--verify-only"],
    "view_integrated_results": ["--open", "--test-results", "--experiments-dir"],
}


@pytest.mark.parametrize("script", sorted(_ARGPARSE_CLIS))
def test_script_help_names_options(script):
    proc = subprocess.run(
        [sys.executable, str(_SCRIPTS / f"{script}.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"{script} --help failed: {proc.stderr}"
    assert "usage" in proc.stdout.lower()
    for option in _ARGPARSE_CLIS[script]:
        assert option in proc.stdout, f"{script} --help missing {option}"


@contextmanager
def _root_logging_to_stderr(keep: logging.Handler):
    """Route root logging away from stdout for the duration.

    An earlier-imported library can leave a stdout-writing handler on the
    root logger; discover_tenants' own basicConfig is then a no-op and its
    log records would corrupt the stdout Argo parses as JSON. Detach every
    root handler except ``keep`` (caplog's capture handler), stand in the
    stderr StreamHandler basicConfig would have installed, restore after.
    """
    root = logging.getLogger()
    saved = [h for h in root.handlers if h is not keep]
    for handler in saved:
        root.removeHandler(handler)
    stderr_handler = logging.StreamHandler(sys.stderr)
    root.addHandler(stderr_handler)
    try:
        yield
    finally:
        root.removeHandler(stderr_handler)
        for handler in saved:
            root.addHandler(handler)


class TestDiscoverTenants:
    """In-process tests for discover_tenants (no argparse; Argo JSON emitter)."""

    @pytest.fixture()
    def mod(self):
        return _load("discover_tenants")

    def _manager(self, tenant_ids):
        manager = MagicMock()
        manager.store.list_all_configs.return_value = [
            types.SimpleNamespace(tenant_id=tid) for tid in tenant_ids
        ]
        return manager

    def test_discover_dedupes_sorts_and_drops_none(self, mod, monkeypatch):
        manager = self._manager(["beta", "alpha", None, "beta"])
        monkeypatch.setattr(mod, "create_default_config_manager", lambda: manager)
        assert mod.discover_tenants() == ["alpha", "beta"]
        manager.store.list_all_configs.assert_called_once_with(
            scope=mod.ConfigScope.ROUTING
        )

    def test_main_prints_json_array(self, mod, monkeypatch, capsys, caplog):
        manager = self._manager(["t2", "t1"])
        monkeypatch.setattr(mod, "create_default_config_manager", lambda: manager)
        with _root_logging_to_stderr(keep=caplog.handler):
            assert mod.main() == 0
        assert capsys.readouterr().out.strip() == '["t1", "t2"]'

    def test_main_no_tenants_returns_error(self, mod, monkeypatch, capsys, caplog):
        manager = self._manager([])
        monkeypatch.setattr(mod, "create_default_config_manager", lambda: manager)
        with (
            _root_logging_to_stderr(keep=caplog.handler),
            caplog.at_level(logging.ERROR, logger="discover_tenants"),
        ):
            assert mod.main() == 1
        assert capsys.readouterr().out.strip() == ""
        assert [
            record.getMessage()
            for record in caplog.records
            if record.name == "discover_tenants" and record.levelno == logging.ERROR
        ] == [
            "No tenants found with routing configs. Auto-optimization requires "
            "at least one tenant to be registered and configured."
        ]


class TestGenerateLangextractTrainingData:
    """Tests for generate_langextract_training_data (no argparse).

    Loads the module against the REAL installed langextract package (the
    provider class is stubbed only at the network seam).
    """

    @pytest.fixture()
    def loaded(self, monkeypatch):
        mod = _load("generate_langextract_training_data")
        provider = MagicMock(name="GeminiLanguageModel")
        monkeypatch.setattr(mod, "GeminiLanguageModel", provider)
        return mod, provider

    def test_initialize_requires_api_key(self, loaded, monkeypatch):
        mod, _ = loaded
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            mod.initialize_langextract()

    def test_initialize_builds_extractor(self, loaded, monkeypatch):
        mod, provider = loaded
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")
        mod.initialize_langextract()
        provider.assert_called_once_with(
            model_id="gemini-2.0-flash-exp", api_key="test-key"
        )

    def test_extract_returns_first_scored_output_text(self, loaded, monkeypatch):
        mod, provider = loaded
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")
        scored = MagicMock()
        scored.output = '{"search_modality": "video"}'
        provider.return_value.infer.return_value = iter([[scored]])
        extractor = mod.initialize_langextract()
        assert extractor.extract("analyze this") == '{"search_modality": "video"}'
        provider.return_value.infer.assert_called_once_with(["analyze this"])

    def test_create_extraction_prompt_embeds_query_and_schema(self, loaded):
        mod, _ = loaded
        prompt = mod.create_extraction_prompt("Show me videos about budget")
        assert 'Query: "Show me videos about budget"' in prompt
        assert '"search_modality": "video" | "text" | "both"' in prompt
        assert '"generation_type": "raw" | "summary" | "detailed"' in prompt
        assert '"recommended_tier": 1 | 2 | 3 | 4' in prompt


class TestSetupGliner:
    """Tests for setup_gliner.download_gliner_models with stubbed gliner/torch."""

    def test_downloads_all_four_models(self, monkeypatch, capsys):
        model = MagicMock()
        model.predict_entities.return_value = [
            {"text": "videos", "label": "video_content"}
        ]
        gliner_stub = types.ModuleType("gliner")
        gliner_stub.GLiNER = MagicMock()
        gliner_stub.GLiNER.from_pretrained.return_value = model
        torch_stub = types.ModuleType("torch")
        torch_stub.cuda = types.SimpleNamespace(is_available=lambda: False)
        monkeypatch.setitem(sys.modules, "gliner", gliner_stub)
        monkeypatch.setitem(sys.modules, "torch", torch_stub)

        mod = _load("setup_gliner")
        assert mod.download_gliner_models() is True

        loaded = [c.args[0] for c in gliner_stub.GLiNER.from_pretrained.call_args_list]
        assert loaded == [
            "urchade/gliner_multi-v2.1",
            "urchade/gliner_large-v2.1",
            "urchade/gliner_medium-v2.1",
            "urchade/gliner_small-v2.1",
        ]
        model.predict_entities.assert_called_with(
            "Show me videos about machine learning",
            ["video_content", "text_content", "machine_learning"],
            threshold=0.3,
        )
        out = capsys.readouterr().out
        assert "Device: cpu" in out
        assert "GLiNER setup complete!" in out


class TestSeedBrightCorpus:
    """Tests for seed_bright_corpus row loading (Vespa paths need a live cluster)."""

    def test_load_probe_rows_assigns_query_ids(self):
        mod = _load("seed_bright_corpus")
        rows = mod._load_probe_rows()
        assert len(rows) == 30
        assert [r["query_id"] for r in rows] == [f"bright_q{i}" for i in range(1, 31)]
        assert set(rows[0].keys()) == {
            "query",
            "video_id",
            "segment_id_range",
            "reasoning_type",
            "query_id",
        }
        assert all(r["query"].strip() for r in rows)
        assert all(r["video_id"].strip() for r in rows)


class TestRunExperimentsWithVisualization:
    """main()-level test with the ExperimentTracker boundary stubbed."""

    def test_main_wires_tracker(self, monkeypatch, capsys):
        import inspect

        from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
        from cogniverse_evaluation.core.experiment_tracker import (
            ExperimentTracker as RealExperimentTracker,
        )
        from cogniverse_foundation.config.manager import ConfigManager
        from tests.utils.memory_store import InMemoryConfigStore

        real_signature = inspect.signature(RealExperimentTracker)

        mod = _load("run_experiments_with_visualization")

        tracker = MagicMock(name="tracker_instance")
        tracker.create_or_get_dataset.return_value = "golden_eval_v1"
        tracker.run_all_experiments.return_value = [{"experiment": "e1"}]
        tracker.create_visualization_tables.return_value = {"summary": "table"}

        # Validate every construction against the REAL __init__ signature so an
        # omitted required arg (tenant_id) raises here instead of silently
        # passing — the mock must not hide the constructor's contract.
        def _construct(*args, **kwargs):
            real_signature.bind(*args, **kwargs)
            return tracker

        tracker_cls = MagicMock(name="ExperimentTracker", side_effect=_construct)
        config_manager = ConfigManager(store=InMemoryConfigStore())
        monkeypatch.setattr(
            "cogniverse_foundation.config.utils.create_default_config_manager",
            lambda: config_manager,
        )

        pkg = types.ModuleType("cogniverse_evaluation")
        core = types.ModuleType("cogniverse_evaluation.core")
        et = types.ModuleType("cogniverse_evaluation.core.experiment_tracker")
        et.ExperimentTracker = tracker_cls
        monkeypatch.setitem(sys.modules, "cogniverse_evaluation", pkg)
        monkeypatch.setitem(sys.modules, "cogniverse_evaluation.core", core)
        monkeypatch.setitem(
            sys.modules, "cogniverse_evaluation.core.experiment_tracker", et
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "run_experiments_with_visualization.py",
                "--tenant-id",
                "test:unit",
                "--dataset-name",
                "golden_eval_v1",
                "--profiles",
                "frame_based_colpali",
                "--test-multiple-strategies",
            ],
        )

        mod.main()

        tracker_cls.assert_called_once_with(
            tenant_id="test:unit",
            experiment_project_name="experiments",
            enable_quality_evaluators=True,
            enable_llm_evaluators=False,
            evaluator_name="visual_judge",
            llm_model=None,
            llm_base_url=None,
        )
        tracker.get_experiment_configurations.assert_called_once()
        kwargs = tracker.get_experiment_configurations.call_args.kwargs
        schema_loader = kwargs.pop("schema_loader")
        assert kwargs == {
            "config_manager": config_manager,
            "profiles": ["frame_based_colpali"],
            "strategies": None,
            "all_strategies": True,
        }
        assert type(schema_loader) is FilesystemSchemaLoader
        assert schema_loader.base_path == Path("configs/schemas")
        tracker.create_or_get_dataset.assert_called_once_with(
            dataset_name="golden_eval_v1", csv_path=None, force_new=False
        )
        tracker.run_all_experiments.assert_called_once_with("golden_eval_v1")
        tracker.print_visualization.assert_called_once_with({"summary": "table"})
        tracker.save_results.assert_called_once_with(
            {"summary": "table"}, [{"experiment": "e1"}]
        )
        tracker.generate_html_report.assert_called_once_with()
        assert "All experiments completed!" in capsys.readouterr().out


class TestRunIngestion:
    """The inline pipeline-builder branches must wire config_manager, or
    VideoIngestionPipelineBuilder.build() raises ValueError at runtime (the
    helper-built test/simple paths already wire it; the media-root and advanced
    branches did not)."""

    def _self_returning(self, name, methods):
        builder = MagicMock(name=name)
        for m in methods:
            getattr(builder, m).return_value = builder
        return builder

    def test_media_root_branch_wires_config_manager(self, monkeypatch):
        import asyncio

        from cogniverse_foundation.config import utils as config_utils

        mod = _load("run_ingestion")

        config_manager = object()
        monkeypatch.setattr(
            config_utils, "create_default_config_manager", lambda: config_manager
        )
        monkeypatch.setattr(config_utils, "get_config", lambda **kwargs: MagicMock())

        config_builder = self._self_returning(
            "config_builder",
            (
                "backend",
                "media_root_uri",
                "video_dir",
                "output_dir",
                "max_frames_per_video",
            ),
        )
        config_builder.build.return_value = MagicMock(name="config")
        monkeypatch.setattr(mod, "create_config", lambda: config_builder)

        builder = self._self_returning(
            "pipeline_builder",
            (
                "with_tenant_id",
                "with_config_manager",
                "with_config",
                "with_schema",
                "with_debug",
                "with_concurrency",
            ),
        )
        pipeline = MagicMock(name="pipeline")
        pipeline.get_video_files.return_value = []
        builder.build.return_value = pipeline
        monkeypatch.setattr(mod, "create_pipeline", lambda: builder)

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "run_ingestion.py",
                "--tenant-id",
                "acme:acme",
                "--media-root-uri",
                "s3://corpus/",
                "--profile",
                "p1",
                "--backend",
                "vespa",
            ],
        )

        asyncio.run(mod.main_async())

        builder.with_config_manager.assert_called_once_with(config_manager)


class TestViewIntegratedResults:
    """main()-level test with the report generator and browser stubbed."""

    def test_main_generates_report_and_opens_browser(self, monkeypatch, tmp_path):
        mod = _load("view_integrated_results")
        report = tmp_path / "report.html"
        report.write_text("<html></html>")

        gen = MagicMock(return_value=report)
        opened = []
        monkeypatch.setattr(mod, "generate_integrated_report", gen)
        monkeypatch.setattr(mod.webbrowser, "open", lambda url: opened.append(url))
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "view_integrated_results.py",
                "--open",
                "--test-results",
                "results.json",
                "--experiments-dir",
                "experiments",
            ],
        )

        mod.main()

        gen.assert_called_once_with(
            test_results_file="results.json", experiment_results_dir="experiments"
        )
        assert opened == [f"file://{report.absolute()}"]

    def test_main_without_open_skips_browser(self, monkeypatch, tmp_path):
        mod = _load("view_integrated_results")
        gen = MagicMock(return_value=tmp_path / "report.html")
        browser = MagicMock()
        monkeypatch.setattr(mod, "generate_integrated_report", gen)
        monkeypatch.setattr(mod.webbrowser, "open", browser)
        monkeypatch.setattr(sys, "argv", ["view_integrated_results.py"])

        mod.main()

        gen.assert_called_once_with(test_results_file=None, experiment_results_dir=None)
        browser.assert_not_called()


class TestGenerateTabbedHtmlReport:
    """Unit tests for the pure HTML formatting helpers."""

    @pytest.fixture()
    def mod(self):
        return _load("generate_tabbed_html_report")

    def test_format_video_tag(self, mod):
        assert (
            mod.format_video_tag("v1", ["v1", "v2"])
            == '<span class="video-tag correct-video">✓ v1</span>'
        )
        assert (
            mod.format_video_tag("v3", ["v1", "v2"])
            == '<span class="video-tag incorrect-video">✗ v3</span>'
        )

    def test_format_position(self, mod):
        assert mod.format_position(1) == '<span class="position first">1</span>'
        assert mod.format_position(3) == '<span class="position">3</span>'

    @pytest.mark.parametrize(
        ("mrr", "expected"),
        [
            (0.7, '<span class="metric-badge metric-good">MRR: 0.700</span>'),
            (0.3, '<span class="metric-badge metric-medium">MRR: 0.300</span>'),
            (0.299, '<span class="metric-badge metric-poor">MRR: 0.299</span>'),
        ],
    )
    def test_format_metric_badge_thresholds(self, mod, mrr, expected):
        assert mod.format_metric_badge(mrr) == expected

    def test_tabs_are_the_profiles_and_strategies_of_the_results(
        self, mod, monkeypatch, tmp_path
    ):
        monkeypatch.chdir(tmp_path)
        query = {
            "query": "a red tram",
            "expected": ["v1"],
            "results": ["v1"],
            "metrics": {"mrr": 1.0},
        }
        ran = {"queries": [query], "aggregate_metrics": {"mrr": {"mean": 1.0}}}
        results = tmp_path / "results.json"
        results.write_text(
            json.dumps(
                {
                    "results": [
                        {
                            "profile": "clips_30s",
                            "strategies": {
                                "binary_binary": {"name": "Binary Visual", **ran},
                                "bm25_only": {"name": "Text Only", **ran},
                            },
                        },
                        {"profile": "clips_6s", "strategies": None, **ran},
                    ]
                }
            )
        )

        mod.generate_html_report(str(results))

        [report] = (tmp_path / "outputs").rglob("*.html")
        html = report.read_text()
        assert re.findall(r"showProfile\('([^']+)'\)\">([^<]+)<", html) == [
            ("clips_30s", "clips_30s"),
            ("clips_6s", "clips_6s"),
        ]
        assert re.findall(r"showStrategy\('([^']+)', '([^']+)'\)\">([^<]+)<", html) == [
            ("clips_30s", "binary_binary", "Binary Visual"),
            ("clips_30s", "bm25_only", "Text Only"),
            ("clips_6s", "default", "Default"),
        ]
        assert html.count("<td>a red tram</td>") == 3


_OWNER_PID_LABEL = "cogniverse-test-owner-pid"
_TINY_IMAGE = "busybox:1.36"


def _docker(*args: str) -> str:
    done = subprocess.run(["docker", *args], capture_output=True, text=True, check=True)
    return done.stdout.strip()


def _free_port() -> int:
    return _free_ports(1)[0]


def _free_ports(count: int) -> list[int]:
    """``count`` distinct free ports, all held open while they are picked."""
    with ExitStack() as stack:
        socks = [stack.enter_context(socket.socket()) for _ in range(count)]
        for sock in socks:
            sock.bind(("127.0.0.1", 0))
        return [sock.getsockname()[1] for sock in socks]


def _sleeping_container(*name: str) -> str:
    return _docker(
        "run",
        "-d",
        *name,
        "--label",
        f"cogniverse-test-owner-pid={os.getpid()}",
        _TINY_IMAGE,
        "sleep",
        "300",
    )


def _chart_phoenix_image() -> str:
    values = yaml.safe_load(
        (_SCRIPTS.parent / "charts" / "cogniverse" / "values.yaml").read_text()
    )
    image = values["phoenix"]["image"]
    return f"{image['repository']}:{image['tag']}@{image['digest']}"


def test_start_phoenix_runs_the_image_the_chart_pins():
    mod = _load("start_phoenix")

    default = inspect.signature(mod.PhoenixServer).parameters["image"].default

    assert default == _chart_phoenix_image()


def test_start_phoenix_has_no_in_process_server_mode(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(_SCRIPTS / "start_phoenix.py"), "--no-docker", "status"],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tmp_path,
    )

    assert proc.returncode == 2
    assert proc.stderr.splitlines()[-1] == (
        "start_phoenix.py: error: unrecognized arguments: --no-docker"
    )


@pytest.mark.requires_docker
class TestStartPhoenix:
    """start_phoenix.py stops only the container its own start launched,
    identified by the id recorded at launch, never by name."""

    @staticmethod
    def _server(mod, tmp_path, name: str):
        return mod.PhoenixServer(
            data_dir=str(tmp_path),
            port=_free_port(),
            container_name=name,
            image=_TINY_IMAGE,
            labels={_OWNER_PID_LABEL: str(os.getpid())},
        )

    def test_a_same_named_container_it_did_not_start_is_never_touched(self, tmp_path):
        mod = _load("start_phoenix")
        name = f"phoenix-server-{uuid.uuid4().hex[:8]}"
        foreign_id = _sleeping_container("--name", name)
        try:
            server = self._server(mod, tmp_path, name)
            server.stop()
            after_stop = _docker(
                "inspect", "--format", "{{.Id}} {{.State.Running}}", name
            )
            with pytest.raises(SystemExit) as exited:
                server.start(background=True)
            after_start = _docker(
                "inspect", "--format", "{{.Id}} {{.State.Running}}", name
            )
        finally:
            subprocess.run(
                ["docker", "rm", "-f", foreign_id, name], capture_output=True
            )

        assert after_stop == f"{foreign_id} true"
        assert exited.value.code == 1
        assert after_start == f"{foreign_id} true"
        assert server.pid_file.exists() is False

    def test_stop_removes_the_container_its_foreground_start_launched(
        self, tmp_path, monkeypatch
    ):
        mod = _load("start_phoenix")
        registered: dict[str, list] = {"atexit": [], "signal": []}
        monkeypatch.setattr(mod.atexit, "register", registered["atexit"].append)
        monkeypatch.setattr(
            mod.signal,
            "signal",
            lambda signum, handler: registered["signal"].append((signum, handler)),
        )
        name = f"phoenix-server-{uuid.uuid4().hex[:8]}"
        server = self._server(mod, tmp_path, name)

        try:
            server.start(background=False)
            recorded = server.pid_file.read_text().strip()
            launched = _docker(
                "ps",
                "-a",
                "--no-trunc",
                "--filter",
                f"id={recorded}",
                "--format",
                '{{.ID}} {{.Names}} {{.Label "cogniverse-test-owner-pid"}}',
            )
            server.stop()
            remaining = _docker(
                "ps", "-a", "-q", "--no-trunc", "--filter", f"id={recorded}"
            )
        finally:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)

        assert launched == f"{recorded} {server.container_name} {os.getpid()}"
        assert registered == {
            "atexit": [server.stop],
            "signal": [
                (signal.SIGINT, server._signal_handler),
                (signal.SIGTERM, server._signal_handler),
            ],
        }
        assert remaining == ""
        assert server.pid_file.exists() is False

    def test_a_failed_stop_of_its_own_container_is_raised_and_the_record_kept(
        self, tmp_path, monkeypatch
    ):
        mod = _load("start_phoenix")
        own_id = _sleeping_container()
        server = self._server(mod, tmp_path, f"phoenix-server-{uuid.uuid4().hex[:8]}")
        dead_daemon = f"unix://{tmp_path / 'no-docker.sock'}"
        try:
            monkeypatch.setenv("DOCKER_HOST", dead_daemon)
            unrecorded_stop = server.stop()
            server.pid_file.write_text(own_id)
            with pytest.raises(RuntimeError) as raised:
                server.stop()
            listing = ("ps", "-a", "-q", "--no-trunc", "--filter", f"id={own_id}")
            refused = subprocess.run(
                ["docker", *listing], capture_output=True, text=True
            )
            monkeypatch.delenv("DOCKER_HOST")
            running = _docker("inspect", "--format", "{{.State.Running}}", own_id)
        finally:
            monkeypatch.delenv("DOCKER_HOST", raising=False)
            _docker("rm", "-f", own_id)

        assert unrecorded_stop is None
        assert refused.returncode == 1
        assert str(raised.value) == (
            f"docker {' '.join(listing)} failed (exit 1) for the Phoenix "
            f"container recorded in {server.pid_file}: {refused.stderr.strip()}"
        )
        assert dead_daemon in refused.stderr
        assert server.pid_file.read_text() == own_id
        assert running == "true"


_GREEN, _YELLOW, _NC = "\x1b[0;32m", "\x1b[1;33m", "\x1b[0m"


@pytest.mark.requires_docker
class TestStartPhoenixShell:
    """start_phoenix.sh acts only on the container its own start recorded in
    $PHOENIX_DATA_DIR/phoenix.cid, never on a name."""

    @staticmethod
    def _env(tmp_path, name: str, **extra: str) -> dict[str, str]:
        port, otlp_port = _free_ports(2)
        return {
            **os.environ,
            "PHOENIX_DATA_DIR": str(tmp_path),
            "PHOENIX_CONTAINER_NAME": name,
            "PHOENIX_IMAGE": _TINY_IMAGE,
            "PHOENIX_PORT": str(port),
            "PHOENIX_OTLP_PORT": str(otlp_port),
            "PHOENIX_LABELS": f"{_OWNER_PID_LABEL}={os.getpid()}",
            **extra,
        }

    @staticmethod
    def _run(command: str, env: dict[str, str]) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", str(_SCRIPTS / "start_phoenix.sh"), command],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )

    def test_a_same_named_container_it_did_not_start_is_never_touched(self, tmp_path):
        name = f"phoenix-server-{uuid.uuid4().hex[:8]}"
        env = self._env(tmp_path, name)
        cid_file = tmp_path / "phoenix.cid"
        foreign_id = _sleeping_container("--name", name)
        try:
            stopped = self._run("stop", env)
            after_stop = _docker(
                "inspect", "--format", "{{.Id}} {{.State.Running}}", name
            )
            started = self._run("start", env)
            after_start = _docker(
                "inspect", "--format", "{{.Id}} {{.State.Running}}", name
            )
        finally:
            subprocess.run(
                ["docker", "rm", "-f", foreign_id, name], capture_output=True
            )

        no_record = f"{_YELLOW}No Phoenix container recorded in {cid_file}{_NC}\n"
        assert (stopped.returncode, stopped.stdout) == (0, no_record)
        assert after_stop == f"{foreign_id} true"
        assert (started.returncode, started.stdout) == (
            125,
            f"{_GREEN}Starting Phoenix server...{_NC}\n{no_record}",
        )
        assert f'"{foreign_id}"' in started.stderr
        assert after_start == f"{foreign_id} true"
        assert cid_file.exists() is False

    def test_stop_removes_the_container_its_start_launched(self, tmp_path):
        name = f"phoenix-server-{uuid.uuid4().hex[:8]}"
        env = self._env(tmp_path, name)
        cid_file = tmp_path / "phoenix.cid"
        try:
            started = self._run("start", env)
            recorded = cid_file.read_text().strip()
            launched = _docker(
                "ps",
                "-a",
                "--no-trunc",
                "--filter",
                f"id={recorded}",
                "--format",
                '{{.ID}} {{.Names}} {{.Label "cogniverse-test-owner-pid"}}',
            )
            stopped = self._run("stop", env)
            remaining = _docker(
                "ps", "-a", "-q", "--no-trunc", "--filter", f"id={recorded}"
            )
        finally:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)

        assert (started.returncode, started.stdout) == (
            0,
            f"{_GREEN}Starting Phoenix server...{_NC}\n"
            f"{_YELLOW}No Phoenix container recorded in {cid_file}{_NC}\n"
            f"{_GREEN}Phoenix started on http://localhost:{env['PHOENIX_PORT']}{_NC}\n"
            f"{_GREEN}Data directory: {tmp_path}{_NC}\n",
        ), started.stderr
        assert launched == f"{recorded} {name} {os.getpid()}"
        assert (stopped.returncode, stopped.stdout) == (
            0,
            f"{_GREEN}Stopping Phoenix server...{_NC}\n{_GREEN}Phoenix stopped{_NC}\n",
        )
        assert remaining == ""
        assert cid_file.exists() is False

    def test_a_failed_stop_of_its_own_container_exits_non_zero_keeping_the_record(
        self, tmp_path
    ):
        cid_file = tmp_path / "phoenix.cid"
        dead_daemon = f"unix://{tmp_path / 'no-docker.sock'}"
        env = self._env(
            tmp_path, f"phoenix-server-{uuid.uuid4().hex[:8]}", DOCKER_HOST=dead_daemon
        )
        own_id = _sleeping_container()
        try:
            cid_file.write_text(own_id)
            stopped = self._run("stop", env)
            refused = subprocess.run(
                ["docker", "ps", "-a", "-q", "--no-trunc", "-f", f"id={own_id}"],
                env=env,
                capture_output=True,
                text=True,
            )
            running = _docker("inspect", "--format", "{{.State.Running}}", own_id)
        finally:
            _docker("rm", "-f", own_id)

        assert refused.returncode == 1
        assert (stopped.returncode, stopped.stdout, stopped.stderr) == (
            1,
            "",
            refused.stderr,
        )
        assert dead_daemon in refused.stderr
        assert cid_file.read_text() == own_id
        assert running == "true"


class TestSetupEvaluationScriptContract:
    """setup_evaluation.sh's Step 6 command must satisfy the real argparse
    contract of run_experiments_with_visualization.py and name a profile that
    actually has a schema file — no argparse/filesystem mocking."""

    def _shell_tokens(self):
        import shlex

        text = (_SCRIPTS / "setup_evaluation.sh").read_text()
        line = next(
            ln
            for ln in text.splitlines()
            if "run_experiments_with_visualization.py" in ln
        )
        after = line.split("run_experiments_with_visualization.py", 1)[1]
        return shlex.split(after)

    def _recognized_flags(self):
        import re

        out = subprocess.run(
            [
                sys.executable,
                str(_SCRIPTS / "run_experiments_with_visualization.py"),
                "--help",
            ],
            capture_output=True,
            text=True,
        )
        return set(re.findall(r"--[a-z][a-z-]+", out.stdout))

    def test_setup_script_matches_real_cli_contract(self):
        tokens = self._shell_tokens()
        shell_flags = {t for t in tokens if t.startswith("--")}
        recognized = self._recognized_flags()

        assert "--max-queries" not in shell_flags
        assert shell_flags <= recognized, shell_flags - recognized
        assert "--tenant-id" in shell_flags
        assert "--strategies" in shell_flags
        assert tokens[tokens.index("--strategies") + 1] == "binary_binary"

        profile = tokens[tokens.index("--profiles") + 1]
        shipped = json.loads((_SCRIPTS.parent / "configs/config.json").read_text())
        backend = shipped["backend"]
        assert profile == backend["default_profiles"]["video"]["profile"]
        schema = backend["profiles"][profile]["schema_name"]
        assert "binary_binary" in {
            rank_profile["name"]
            for rank_profile in json.loads(
                (
                    _SCRIPTS.parent / "configs" / "schemas" / f"{schema}_schema.json"
                ).read_text()
            )["rank_profiles"]
        }


def test_release_manifest_imports_only_root_declared_distributions():
    import ast
    import importlib.metadata
    import tomllib

    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    tree = ast.parse((_SCRIPTS / "release_manifest.py").read_text())
    top_level = {
        (node.module if isinstance(node, ast.ImportFrom) else alias.name).split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
        if not isinstance(node, ast.ImportFrom) or node.level == 0
    }
    third_party = sorted(top_level - set(sys.stdlib_module_names) - {"__future__"})
    providers = importlib.metadata.packages_distributions()
    root = tomllib.loads((_SCRIPTS.parent / "pyproject.toml").read_text())
    declared = {
        canonicalize_name(Requirement(spec).name): spec
        for spec in root["project"]["dependencies"]
    }

    assert third_party == ["packaging", "requests"]
    assert {canonicalize_name(d) for d in providers["packaging"]} == {"packaging"}
    assert {canonicalize_name(d) for d in providers["requests"]} == {"requests"}
    assert declared["packaging"] == "packaging==26.0"
    assert declared["requests"] == "requests==2.33.1"
