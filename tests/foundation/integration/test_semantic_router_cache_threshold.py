"""The response cache reuses an entry for the identical request and no other.

Near-match caching answers a request out of a *different* request's entry
whenever the two embed closer than a threshold. The shipped configuration
keeps every decision on ``mode: exact`` and the router serves no embedding
model to match on, so these drive the real router with the requests a
similarity match would cross:

  * the recorded incident pair - one numbered topic answered for another;
  * every query of the shipped evaluation corpus, sent as one tenant;
  * the same query differing only by trailing whitespace.

The stub numbers the calls that reached it and echoes the prompt, so a crossed
answer is a repeated call number under the wrong echo, and the router's own
cache counters say which operations ran.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest
import requests
import yaml

from tests.utils.semantic_router_stack import CHART_VALUES, render_router_config

pytestmark = [pytest.mark.integration]

_REPO = Path(__file__).resolve().parents[3]
_CORPUS = (
    _REPO / "data" / "testset" / "evaluation" / "sample_videos_retrieval_queries.json"
)

# The pair that produced the incident: a near match served the answer to one
# numbered topic for another.
_INCIDENT_PAIR = ("topic 5", "topic 2")
_WHITESPACE_VARIANTS = 10

_TENANT = "exact-cache-tenant"
_TIER = "free"
_DECISION = "free-default"

_CACHE_OPERATION = re.compile(
    r"^llm_response_cache_operation_duration_seconds_count\{(?P<labels>[^}]*)\} "
    r"(?P<count>\S+)$"
)
_LABEL = re.compile(r'(\w+)="([^"]*)"')


def _router_exec(container: str, *command: str) -> str:
    """Run ``command`` inside the router container; its listeners for metrics
    and management bind there and are not published."""
    return subprocess.run(
        ["docker", "exec", container, *command],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    ).stdout


def _cache_operations(container: str) -> dict[tuple[str, str], int]:
    """The router's response-cache operation counts, by (operation, status)."""
    port = yaml.safe_load(CHART_VALUES.read_text())["semanticRouter"]["router"][
        "metricsPort"
    ]
    scrape = _router_exec(
        container, "curl", "--fail", "--silent", f"http://127.0.0.1:{port}/metrics"
    )
    counts: dict[tuple[str, str], int] = {}
    for line in scrape.splitlines():
        match = _CACHE_OPERATION.match(line)
        if match is None:
            continue
        labels = dict(_LABEL.findall(match["labels"]))
        key = (labels["operation"], labels["status"])
        counts[key] = counts.get(key, 0) + int(float(match["count"]))
    return counts


def _ask(base_url: str, prompt: str) -> dict:
    """One completion as the module's tenant: path, decision, call and echo."""
    response = requests.post(
        f"{base_url.rstrip('/')}/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": prompt}]},
        headers={"x-authz-user-id": _TENANT, "x-authz-user-groups": _TIER},
        timeout=30,
    )
    assert response.status_code == 200, response.text[:400]
    reflected = json.loads(response.json()["choices"][0]["message"]["content"])
    return {
        "path": response.headers["x-vsr-response-path"],
        "decision": response.headers["x-vsr-selected-decision"],
        "call": reflected["call_index"],
        "echo": reflected["echo"],
    }


def _corpus_queries() -> list[str]:
    return sorted({row["query"] for row in json.loads(_CORPUS.read_text())})


@pytest.fixture(scope="module")
def replayed(semantic_router_stack) -> dict:
    """Every population sent through the router once, in a fixed order, with
    the router's cache counters read on either side."""
    base_url = semantic_router_stack["base_url"]
    router = semantic_router_stack["router_container"]
    queries = _corpus_queries()
    before = _cache_operations(router)
    first = [_ask(base_url, query) for query in queries]
    again = [_ask(base_url, query) for query in queries]
    spaced = [_ask(base_url, query + " ") for query in queries[:_WHITESPACE_VARIANTS]]
    incident = [
        _ask(base_url, prompt) for prompt in (*_INCIDENT_PAIR, _INCIDENT_PAIR[0])
    ]
    after = _cache_operations(router)
    return {
        "queries": queries,
        "first": first,
        "again": again,
        "spaced": spaced,
        "incident": incident,
        "operations": {
            key: after.get(key, 0) - before.get(key, 0)
            for key in sorted(set(before) | set(after))
            if after.get(key, 0) != before.get(key, 0)
        },
        "router": router,
    }


class TestOnlyTheIdenticalRequestIsReused:
    def test_the_corpus_supplies_the_queries(self, replayed):
        """Derived from the shipped corpus, not from a list written here."""
        assert len(replayed["queries"]) == 95
        assert len(set(replayed["queries"])) == 95
        assert set(_INCIDENT_PAIR) & set(replayed["queries"]) == set()

    def test_every_corpus_query_is_its_own_upstream_call(self, replayed):
        first = replayed["first"]
        assert [leg["echo"] for leg in first] == replayed["queries"]
        assert [leg["path"] for leg in first] == ["upstream"] * 95
        assert [leg["decision"] for leg in first] == [_DECISION] * 95
        assert len({leg["call"] for leg in first}) == 95

    def test_every_repeat_is_answered_from_its_own_entry(self, replayed):
        again = replayed["again"]
        assert [leg["path"] for leg in again] == ["cache"] * 95
        assert [leg["echo"] for leg in again] == replayed["queries"]
        assert [leg["call"] for leg in again] == [
            leg["call"] for leg in replayed["first"]
        ]

    def test_a_trailing_space_is_a_separate_entry(self, replayed):
        """The closest a request gets to another without being it: the stored
        query plus one space reaches the backend and is answered as sent."""
        spaced = replayed["spaced"]
        stored = {leg["call"] for leg in replayed["first"]}
        assert [(leg["path"], leg["echo"]) for leg in spaced] == [
            ("upstream", query + " ")
            for query in replayed["queries"][:_WHITESPACE_VARIANTS]
        ]
        assert {leg["call"] for leg in spaced} & stored == set()
        assert len({leg["call"] for leg in spaced}) == _WHITESPACE_VARIANTS

    def test_the_incident_pair_never_shares_an_entry(self, replayed):
        """'topic 5' answered 'topic 2' when the cache matched on similarity."""
        five, two, five_again = replayed["incident"]
        assert (five["path"], five["echo"]) == ("upstream", "topic 5")
        assert (two["path"], two["echo"]) == ("upstream", "topic 2")
        assert two["call"] != five["call"]
        assert five_again == {**five, "path": "cache"}

    def test_the_router_ran_exact_lookups_and_stores_and_nothing_else(self, replayed):
        """One exact lookup per request and one exact store per miss; a
        similarity lookup or store would be another operation in this dict."""
        misses = 95 + _WHITESPACE_VARIANTS + 2
        hits = 95 + 1
        assert replayed["operations"] == {
            ("lookup_exact", "hit"): hits,
            ("lookup_exact", "miss"): misses,
            ("store_exact", "success"): misses,
        }

    def test_the_router_serves_no_embedding_model(self, replayed):
        """The router's own inventory of embedding models it can match with."""
        inventory = json.loads(
            _router_exec(
                replayed["router"],
                "curl",
                "--fail",
                "--silent",
                "http://127.0.0.1:8080/api/v1/inventory/embedding-models",
            )
        )
        assert inventory == {"models": [], "count": 0}


def test_the_shipped_configuration_keys_every_decision_on_the_exact_request():
    config = yaml.safe_load(render_router_config())
    modes = {
        f"{recipe['name']}/{decision['name']}": [
            plugin["configuration"]["mode"]
            for plugin in decision["plugins"]
            if plugin["type"] == "response_cache"
        ]
        for recipe in config["recipes"]
        for decision in recipe["decisions"]
    }
    assert modes == {
        "default/pro-default": ["exact"],
        "default/free-default": ["exact"],
        "default/base-default": ["exact"],
        "classification/classification-pro": ["exact"],
        "classification/classification-free": ["exact"],
        "classification/classification-base": ["exact"],
        "vision/vision-pro": ["exact"],
        "vision/vision-free": ["exact"],
        "vision/vision-base": ["exact"],
        "short-reasoning/short-reasoning-pro": ["exact"],
        "short-reasoning/short-reasoning-free": ["exact"],
        "short-reasoning/short-reasoning-base": ["exact"],
        "answer/answer-pro": ["exact"],
        "answer/answer-free": ["exact"],
        "answer/answer-base": ["exact"],
    }
    assert "model_catalog" not in config["global"]
