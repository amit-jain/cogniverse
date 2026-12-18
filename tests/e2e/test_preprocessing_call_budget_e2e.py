"""The orchestrator's cutoff for each preprocessing step covers the step.

OrchestratorAgent posts every plan step to ``/agents/{agent}/process`` with
the agent's configured ``timeout`` as the read timeout, and a step that runs
past it is dropped: the run turns partial even when the agent finished a
moment later. So the cutoff must hold an ordinary call on the chat model the
cluster serves, not only a fast one.

Each call is a question the tenant has never asked, from a tenant minted for
this module, so the tenant-scoped LM response cache answers none of them and
every sample is a real model call. The cutoffs are read from the ConfigMap the
runtime runs.

Measured on the in-cluster student (google/gemma-4-e4b-it), 20 uncached calls
per agent while another integration suite drove the same model:

  entity_extraction_agent  p50 3.3s  p90 6.4s  p95 7.9s  max 12.0s
  query_enhancement_agent  p50 5.8s  p90 6.5s  p95 6.8s  max 16.5s
  profile_selection_agent  p50 7.0s  p90 7.5s  p95 8.4s  max 20.7s

Each cutoff is 3 x p95, rounded up to 5 s.
"""

from __future__ import annotations

import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import httpx
import pytest

from tests.e2e.cluster import KUBECTL_CONTEXT, RUNTIME
from tests.e2e.tenants import register_tenant_and_wait, unique_id

pytestmark = [pytest.mark.e2e, pytest.mark.integration]

PREPROCESSING_AGENTS = (
    "entity_extraction_agent",
    "query_enhancement_agent",
    "profile_selection_agent",
)
TRUTH = (
    Path(__file__).resolve().parents[2]
    / "data/testset/evaluation/sample_videos_retrieval_queries.json"
)


def _truth_queries() -> list[str]:
    """Per video, the first answer phrase and first question no other video
    shares: short keyword phrases and long natural-language questions."""
    rows = json.loads(TRUTH.read_text())
    owners: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        owners[row["query"]].add(row["expected_videos"][0])
    queries = []
    for video in sorted({row["expected_videos"][0] for row in rows}):
        for kind in ("answer_phrase", "question"):
            queries.append(
                next(
                    row["query"]
                    for row in rows
                    if row["expected_videos"][0] == video
                    and row["query_type"] == kind
                    and owners[row["query"]] == {video}
                )
            )
    return queries


def _deployed_timeouts() -> dict[str, int]:
    out = subprocess.run(
        [
            "kubectl",
            "--context",
            KUBECTL_CONTEXT,
            "-n",
            "cogniverse",
            "get",
            "configmap",
            "cogniverse-config",
            "-o",
            "jsonpath={.data.config\\.json}",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout
    agents = json.loads(out)["agents"]
    return {name: agents[name]["timeout"] for name in PREPROCESSING_AGENTS}


@pytest.fixture(scope="module")
def fresh_tenant() -> str:
    tenant_id = unique_id("budget")
    register_tenant_and_wait(tenant_id)
    return tenant_id


def test_the_corpus_gives_twenty_distinct_questions():
    queries = _truth_queries()
    assert (len(queries), len(set(queries))) == (20, 20)


def test_the_cluster_runs_the_measured_cutoffs():
    assert _deployed_timeouts() == {
        "entity_extraction_agent": 25,
        "query_enhancement_agent": 25,
        "profile_selection_agent": 30,
    }


def test_uncached_preprocessing_calls_finish_inside_the_cutoff(fresh_tenant):
    cutoffs = _deployed_timeouts()
    failed, over = [], []
    with httpx.Client(timeout=300.0) as client:
        for agent in PREPROCESSING_AGENTS:
            for query in _truth_queries():
                started = time.monotonic()
                response = client.post(
                    f"{RUNTIME}/agents/{agent}/process",
                    json={
                        "agent_name": agent,
                        "query": query,
                        "context": {"tenant_id": fresh_tenant},
                    },
                )
                elapsed = time.monotonic() - started
                if response.status_code != 200:
                    failed.append((agent, query, response.status_code))
                elif elapsed > cutoffs[agent]:
                    over.append((agent, query, round(elapsed, 1)))

    assert failed == []
    assert over == [], f"calls past the orchestrator's cutoff {cutoffs}: {over}"
