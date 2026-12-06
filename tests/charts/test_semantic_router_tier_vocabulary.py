"""The tier the runtime emits must name a group the router binds.

The runtime sends ``x-authz-user-groups: <tier>``; every routing decision is
gated on an ``authz`` condition naming a role, and roles are bound to Groups.
A tier naming no bound group matches no decision, so the router falls through
to ``providers.defaults.model`` and the tier gate is off for that tenant.

The vocabulary lives once, in ``ROUTER_TIERS``; these pin the chart against it
rather than restating it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from cogniverse_foundation.config.unified_config import ROUTER_TIERS
from tests.utils.semantic_router_stack import render_router_config

pytestmark = [pytest.mark.unit]

_REPO = Path(__file__).resolve().parents[2]
_CHART_ROUTER_CONFIG = (
    _REPO / "charts" / "cogniverse" / "files" / "semantic-router" / "config.yaml"
)
_STACK_ROUTER_CONFIG = (
    _REPO / "tests" / "foundation" / "integration" / "_sr_stack" / "sr-config.yaml"
)


def _load(path: Path) -> dict:
    if path == _CHART_ROUTER_CONFIG:
        return yaml.safe_load(render_router_config())
    return yaml.safe_load(path.read_text())


_AUTO_RECIPE = "default"
_RECIPES = ["default", "classification", "vision", "short-reasoning", "answer"]


def _recipe(config: dict, name: str) -> dict:
    (recipe,) = [r for r in config["recipes"] if r["name"] == name]
    return recipe


def _bound_groups(config: dict) -> set[str]:
    return {
        subject["name"]
        for binding in _recipe(config, _AUTO_RECIPE)["signals"]["role_bindings"]
        for subject in binding["subjects"]
        if subject["kind"] == "Group"
    }


def _routing_profiles(config: dict) -> list[dict]:
    """Every recipe, which the router evaluates independently: a tier bound
    only in the auto alias's recipe matches nothing on a request that entered
    through another."""
    assert [recipe["name"] for recipe in config["recipes"]] == _RECIPES
    return config["recipes"]


def _roles_with_a_decision(config: dict) -> set[str]:
    return {
        condition["name"]
        for decision in _recipe(config, _AUTO_RECIPE)["decisions"]
        for condition in decision["rules"]["conditions"]
        if condition["type"] == "authz"
    }


class TestEveryRuntimeTierReachesADecision:
    def test_the_chart_binds_a_group_for_every_tier_the_runtime_emits(self):
        assert ROUTER_TIERS <= _bound_groups(_load(_CHART_ROUTER_CONFIG))

    def test_the_chart_binds_no_group_the_runtime_cannot_emit(self):
        """Containment both ways: a bound group nothing emits is dead config."""
        assert _bound_groups(_load(_CHART_ROUTER_CONFIG)) == set(ROUTER_TIERS)

    def test_every_bound_role_has_a_decision(self):
        """A group bound to a role no decision names still matches nothing."""
        config = _load(_CHART_ROUTER_CONFIG)
        bound_roles = {
            binding["role"]
            for binding in _recipe(config, _AUTO_RECIPE)["signals"]["role_bindings"]
        }
        assert bound_roles == _roles_with_a_decision(config)
        assert bound_roles == {"pro_tier", "free_tier", "base_tier"}

    def test_every_tier_reaches_a_decision_in_every_routing_profile(self):
        """Including the classification recipe: a tier the recipe does not bind
        falls through to providers.defaults.model, which is the tier gate
        silently off for every bounded-output call that tenant makes."""
        config = _load(_CHART_ROUTER_CONFIG)
        for profile in _routing_profiles(config):
            groups = {
                subject["name"]
                for binding in profile["signals"]["role_bindings"]
                for subject in binding["subjects"]
                if subject["kind"] == "Group"
            }
            roles_with_decision = {
                condition["name"]
                for decision in profile["decisions"]
                for condition in decision["rules"]["conditions"]
                if condition["type"] == "authz"
            }
            bound_roles = {
                binding["role"] for binding in profile["signals"]["role_bindings"]
            }
            assert groups == set(ROUTER_TIERS)
            assert bound_roles == roles_with_decision


class TestTheShortReasoningRecipeRunsNoClassifier:
    """A condition of any type but ``authz`` has the router evaluate the
    request content before it can decide."""

    def test_the_recipe_conditions_are_authz_only(self):
        config = _load(_CHART_ROUTER_CONFIG)
        recipe = _recipe(config, "short-reasoning")
        types = [
            condition["type"]
            for decision in recipe["decisions"]
            for condition in decision["rules"]["conditions"]
        ]
        assert types == ["authz"] * 3

    def test_the_recipe_declares_no_classifying_signal(self):
        config = _load(_CHART_ROUTER_CONFIG)
        recipe = _recipe(config, "short-reasoning")
        assert sorted(recipe["signals"]) == ["role_bindings"]


class TestTheAnswerRecipeRunsNoClassifier:
    def test_the_recipe_conditions_are_authz_only(self):
        config = _load(_CHART_ROUTER_CONFIG)
        recipe = _recipe(config, "answer")
        types = [
            condition["type"]
            for decision in recipe["decisions"]
            for condition in decision["rules"]["conditions"]
        ]
        assert types == ["authz"] * 3

    def test_the_recipe_declares_no_classifying_signal(self):
        config = _load(_CHART_ROUTER_CONFIG)
        recipe = _recipe(config, "answer")
        assert sorted(recipe["signals"]) == ["role_bindings"]


class TestTheAutoRecipeRunsNoClassifier:
    """The auto alias decides on the tier alone, as the named entries do."""

    def test_the_recipe_conditions_are_authz_only(self):
        config = _load(_CHART_ROUTER_CONFIG)
        recipe = _recipe(config, _AUTO_RECIPE)
        assert [
            (decision["name"], condition["type"], condition["name"])
            for decision in recipe["decisions"]
            for condition in decision["rules"]["conditions"]
        ] == [
            ("pro-default", "authz", "pro_tier"),
            ("free-default", "authz", "free_tier"),
            ("base-default", "authz", "base_tier"),
        ]

    def test_the_recipe_declares_no_classifying_signal(self):
        config = _load(_CHART_ROUTER_CONFIG)
        assert sorted(_recipe(config, _AUTO_RECIPE)["signals"]) == ["role_bindings"]


class TestTheClassificationRecipeRunsNoClassifier:
    """A condition of any type but ``authz`` has the router evaluate the
    request content before it can decide."""

    def test_the_recipe_conditions_are_authz_only(self):
        config = _load(_CHART_ROUTER_CONFIG)
        recipe = _recipe(config, "classification")
        types = [
            condition["type"]
            for decision in recipe["decisions"]
            for condition in decision["rules"]["conditions"]
        ]
        assert types == ["authz"] * 3

    def test_the_recipe_declares_no_classifying_signal(self):
        config = _load(_CHART_ROUTER_CONFIG)
        recipe = _recipe(config, "classification")
        assert sorted(recipe["signals"]) == ["role_bindings"]

    def test_the_entrypoint_model_is_not_a_catalog_model_or_the_auto_alias(self):
        """The router refuses an entrypoint name that collides with a model or
        a reserved alias, so a collision is a router that will not start."""
        config = _load(_CHART_ROUTER_CONFIG)
        (auto,) = [e for e in config["entrypoints"] if e.get("default")]
        assert auto == {
            "model_names": ["vllm-sr/auto", "auto", "MoM"],
            "recipe": _AUTO_RECIPE,
            "default": True,
        }
        served = {
            name
            for e in config["entrypoints"]
            if not e.get("default")
            for name in e["model_names"]
        }
        catalog = {model["name"] for model in config["providers"]["models"]}
        assert catalog == {"basic-chat", "pro-reasoning"}
        assert served == {
            "cogniverse-classification",
            "cogniverse-vision",
            "cogniverse-short-reasoning",
            "cogniverse-answer",
        }
        assert served & (catalog | set(auto["model_names"])) == set()

    def test_every_entrypoint_names_a_declared_recipe(self):
        config = _load(_CHART_ROUTER_CONFIG)
        declared = {recipe["name"] for recipe in config["recipes"]}
        assert {e["recipe"] for e in config["entrypoints"]} == declared


class TestTheTestStackRoutesTheShippedConfiguration:
    """The stack's router config is a committed twin of the chart's. A twin
    that drifts tests a configuration nothing deploys - which is how a
    semantic cache enabled only in the chart went unexercised."""

    def test_the_twin_routes_exactly_what_the_chart_routes(self):
        chart = _load(_CHART_ROUTER_CONFIG)
        twin = _load(_STACK_ROUTER_CONFIG)
        assert _recipe(twin, _AUTO_RECIPE) == _recipe(chart, _AUTO_RECIPE)
        assert twin["global"] == chart["global"]
        assert twin["listeners"] == chart["listeners"]
        assert twin["version"] == chart["version"] == "v0.5"

    def test_the_twin_serves_exactly_the_charts_entrypoints_and_recipes(self):
        chart = _load(_CHART_ROUTER_CONFIG)
        twin = _load(_STACK_ROUTER_CONFIG)
        assert twin["entrypoints"] == chart["entrypoints"]
        assert twin["recipes"] == chart["recipes"]

    def test_the_twin_and_the_chart_agree_on_the_response_cache_store(self):
        """Including the bounds: the chart reads them from values.yaml, and a
        twin pinned only on the block's shape would absorb a changed TTL."""
        chart = _load(_CHART_ROUTER_CONFIG)["global"]["stores"]
        twin = _load(_STACK_ROUTER_CONFIG)["global"]["stores"]
        assert chart == twin
