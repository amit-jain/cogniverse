"""Every routed LM call site declares which router entry it takes.

The ``auto`` alias serves a pro tenant the reasoning model with thinking
allowed. A bounded-output call - one whose answer is a selection from a fixed
vocabulary, a short structured record, or a one-line transformation - has
nothing to gain from that, so it names the ``cogniverse-classification``
entrypoint instead, which serves the basic model with reasoning off to every
tier.

The two sets are the whole vocabulary: an agent in neither is an agent nobody
classified, and a call site naming something the chart does not serve reaches
the router as an unknown model. Both facts are checked against the shipped
files (``configs/config.json`` and the chart's router config), never against a
list restated here.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
import yaml

from cogniverse_foundation.config.semantic_router import (
    ANSWER_CALL_SITES,
    CLASSIFICATION_CALL_SITES,
    FREE_FORM_CALL_SITES,
    SHORT_REASONING_CALL_SITES,
    routed_model_for,
)
from cogniverse_foundation.config.unified_config import SemanticRouterConfig
from tests.utils.semantic_router_stack import render_router_config

pytestmark = [pytest.mark.unit]

_REPO = Path(__file__).resolve().parents[3]
_SHIPPED_CONFIG = _REPO / "configs" / "config.json"
_LIBS = _REPO / "libs"

# Call sites that are not registered agents: a shared LM seam reached from
# many agents, so it has no agent name of its own, and the search planner and
# answer writer the dispatcher runs in-process for a gateway query.
_NON_AGENT_CALL_SITES = frozenset(
    {
        "cited_answer_agent",
        "dynamic_dspy_module",
        "rlm_inference",
        "search_plan_agent",
        "vlm_interface",
    }
)


def _chart_router_config() -> dict:
    return yaml.safe_load(render_router_config())


def _shipped_agents() -> set[str]:
    return set(json.loads(_SHIPPED_CONFIG.read_text())["agents"])


def _literal_call_sites() -> dict[str, list[str]]:
    """Every ``call_site="..."`` literal in ``libs/``, keyed by value."""
    found: dict[str, list[str]] = {}
    for path in _LIBS.rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            for kw in node.keywords:
                if kw.arg != "call_site":
                    continue
                if isinstance(kw.value, ast.Constant) and isinstance(
                    kw.value.value, str
                ):
                    found.setdefault(kw.value.value, []).append(
                        f"{path.relative_to(_REPO)}:{node.lineno}"
                    )
    return found


class TestTheCatalogCoversTheShippedAgents:
    def test_every_shipped_agent_is_classified_exactly_once(self):
        classified = CLASSIFICATION_CALL_SITES | FREE_FORM_CALL_SITES
        assert _shipped_agents() - classified == set()
        assert CLASSIFICATION_CALL_SITES & FREE_FORM_CALL_SITES == frozenset()

    def test_the_catalog_names_nothing_the_deployment_does_not_run(self):
        """A name in neither configs/config.json nor the non-agent seam list is
        a dead entry the router will never be asked for."""
        classified = (
            CLASSIFICATION_CALL_SITES | FREE_FORM_CALL_SITES | ANSWER_CALL_SITES
        )
        assert classified - _shipped_agents() == set(_NON_AGENT_CALL_SITES)

    def test_the_bounded_output_agents_are_exactly_these(self):
        assert CLASSIFICATION_CALL_SITES == frozenset(
            {
                "code_search_agent",
                "entity_extraction_agent",
                "gateway_agent",
                "orchestrator_agent",
                "profile_selection_agent",
                "query_enhancement_agent",
                "search_agent",
                "search_plan_agent",
                "wiki_search_agent",
            }
        )


class TestTheShortReasoningCallSites:
    """Short free-form calls enter on the short-reasoning entrypoint, whose
    recipe serves each tier the model and reasoning mode the auto alias
    serves it."""

    def test_the_short_reasoning_call_sites_are_exactly_these(self):
        assert SHORT_REASONING_CALL_SITES == frozenset(
            {"deep_research_decomposition", "deep_research_evaluation"}
        )

    def test_a_short_reasoning_call_site_is_in_neither_other_set(self):
        assert SHORT_REASONING_CALL_SITES & CLASSIFICATION_CALL_SITES == frozenset()
        assert SHORT_REASONING_CALL_SITES & FREE_FORM_CALL_SITES == frozenset()

    def test_deep_research_synthesis_stays_on_the_auto_alias(self):
        assert "deep_research_agent" in FREE_FORM_CALL_SITES
        assert (
            routed_model_for(SemanticRouterConfig(), "deep_research_agent")
            == "openai/auto"
        )

    @pytest.mark.parametrize(
        "call_site", ["deep_research_decomposition", "deep_research_evaluation"]
    )
    def test_a_short_reasoning_call_site_takes_the_short_reasoning_entrypoint(
        self, call_site
    ):
        assert (
            routed_model_for(SemanticRouterConfig(), call_site)
            == "openai/cogniverse-short-reasoning"
        )


class TestTheAnswerCallSites:
    """A written answer enters on the answer entrypoint, whose recipe serves
    the reasoning model with reasoning off to every tier."""

    def test_the_answer_call_sites_are_exactly_these(self):
        assert ANSWER_CALL_SITES == frozenset({"cited_answer_agent"})

    def test_an_answer_call_site_is_in_no_other_set(self):
        assert ANSWER_CALL_SITES & CLASSIFICATION_CALL_SITES == frozenset()
        assert ANSWER_CALL_SITES & FREE_FORM_CALL_SITES == frozenset()
        assert ANSWER_CALL_SITES & SHORT_REASONING_CALL_SITES == frozenset()

    def test_the_answer_writer_takes_the_answer_entrypoint(self):
        assert (
            routed_model_for(SemanticRouterConfig(), "cited_answer_agent")
            == "openai/cogniverse-answer"
        )


class TestEveryCallSiteInLibsIsClassified:
    def test_every_literal_call_site_is_in_the_catalog(self):
        classified = (
            CLASSIFICATION_CALL_SITES
            | FREE_FORM_CALL_SITES
            | SHORT_REASONING_CALL_SITES
            | ANSWER_CALL_SITES
        )
        unknown = {
            value: where
            for value, where in _literal_call_sites().items()
            if value not in classified
        }
        assert unknown == {}

    def test_the_dispatcher_and_the_shared_seams_are_the_literal_call_sites(self):
        """The set of literals is small and named, so a new one is a visible
        edit here rather than a silent default onto the auto alias."""
        assert set(_literal_call_sites()) == {
            "coding_agent",
            "deep_research_decomposition",
            "deep_research_evaluation",
            "dynamic_dspy_module",
            "rlm_inference",
            "vlm_interface",
        }


class TestTheModelNameMatchesTheChart:
    def test_the_configured_entries_name_the_charts_entrypoints(self):
        """The runtime's virtual model names are exactly the chart's
        entrypoints: bounded calls on classification, image-bearing calls on
        vision, short free-form calls on short-reasoning, written answers on
        answer, all sent with litellm's openai/ prefix."""
        entrypoints = _chart_router_config()["entrypoints"]
        (auto,) = [e for e in entrypoints if e.get("default")]
        served = {
            name
            for e in entrypoints
            if not e.get("default")
            for name in e["model_names"]
        }
        config = SemanticRouterConfig()
        assert config.routed_model.split("/", 1)[1] in auto["model_names"]
        assert auto["model_names"] == ["vllm-sr/auto", "auto", "MoM"]
        assert config.classification_model.split("/", 1) == [
            "openai",
            "cogniverse-classification",
        ]
        assert config.vision_model.split("/", 1) == ["openai", "cogniverse-vision"]
        assert config.short_reasoning_model.split("/", 1) == [
            "openai",
            "cogniverse-short-reasoning",
        ]
        assert config.answer_model.split("/", 1) == ["openai", "cogniverse-answer"]
        assert served == {
            config.classification_model.split("/", 1)[1],
            config.vision_model.split("/", 1)[1],
            config.short_reasoning_model.split("/", 1)[1],
            config.answer_model.split("/", 1)[1],
        }

    def test_the_free_form_model_is_the_routers_auto_alias(self):
        assert SemanticRouterConfig().routed_model == "openai/auto"

    def test_a_bounded_call_site_takes_the_classification_entrypoint(self):
        config = SemanticRouterConfig()
        assert (
            routed_model_for(config, "search_agent")
            == "openai/cogniverse-classification"
        )

    def test_a_free_form_call_site_takes_the_auto_alias(self):
        config = SemanticRouterConfig()
        assert routed_model_for(config, "summarizer_agent") == "openai/auto"

    def test_an_unclassified_call_site_takes_the_auto_alias(self):
        """The free-form entry is the default: an agent added without a
        classification does not inherit a bounded decision that may not fit
        it."""
        config = SemanticRouterConfig()
        assert routed_model_for(config, "an_agent_added_tomorrow") == "openai/auto"

    def test_the_configured_names_reach_the_serialized_form(self):
        assert SemanticRouterConfig().to_dict() == {
            "enabled": False,
            "semantic_router_url": "",
            "tier_header": "x-authz-user-groups",
            "user_id_header": "x-authz-user-id",
            "routed_model": "openai/auto",
            "response_cache_ttl_seconds": 3600,
            "response_cache_max_entries": 1024,
            "classification_model": "openai/cogniverse-classification",
            "vision_model": "openai/cogniverse-vision",
            "short_reasoning_model": "openai/cogniverse-short-reasoning",
            "answer_model": "openai/cogniverse-answer",
        }
