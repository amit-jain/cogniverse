"""RLM promotion of a dispatch whose input is large."""

from __future__ import annotations

import pytest

from cogniverse_agents import _rlm_promotion
from cogniverse_agents._rlm_promotion import (
    _RLM_PROMOTION_DEFAULT_THRESHOLD,
    _projected_payload_chars,
    configure_rlm_promotion,
    promoted_context,
)
from cogniverse_agents._rlm_promotion import (
    maybe_promote_to_rlm as _maybe_promote_to_rlm,
)

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


class TestProjectedPayloadChars:
    def test_sums_string_field_lengths(self):
        agent_input = {
            "query": "what is X" * 10,  # 90 chars
            "documents": "abc" * 100,  # 300 chars
            "context": "y" * 50,  # 50 chars
        }
        # Approximate: 90 + 300 + 50 = 440. Allow ±20 for str() overhead.
        assert 400 < _projected_payload_chars(agent_input) < 500

    def test_handles_non_string_values(self):
        agent_input = {
            "max_iterations": 5,
            "ratios": [0.1, 0.2],
            "flag": True,
        }
        # Should not raise and produce a non-negative count.
        assert _projected_payload_chars(agent_input) > 0

    def test_empty_input_zero(self):
        assert _projected_payload_chars({}) == 0


class TestPromotionDecision:
    def test_promotes_when_projected_exceeds_cutoff(self):
        big_value = "X" * (_RLM_PROMOTION_DEFAULT_THRESHOLD)  # well above 75%
        agent_input = {"query": "q", "context": big_value}
        _maybe_promote_to_rlm("search_agent", agent_input)
        assert agent_input["rlm"]["enabled"] is True
        assert agent_input["rlm"]["auto_detect"] is True
        assert (
            agent_input["rlm"]["context_threshold"] == _RLM_PROMOTION_DEFAULT_THRESHOLD
        )

    def test_does_not_promote_when_under_cutoff(self):
        agent_input = {"query": "small", "context": "small context"}
        _maybe_promote_to_rlm("search_agent", agent_input)
        assert "rlm" not in agent_input

    def test_promotion_only_for_promotable_agents(self):
        big_value = "X" * (_RLM_PROMOTION_DEFAULT_THRESHOLD)
        agent_input = {"query": "q", "context": big_value}
        # Routing / gateway / orchestrator agents are NOT in the promotable
        # set — they do not accept an rlm field on their input schema.
        _maybe_promote_to_rlm("gateway_agent", agent_input)
        assert "rlm" not in agent_input
        _maybe_promote_to_rlm("entity_extraction_agent", agent_input)
        assert "rlm" not in agent_input

    def test_caller_explicit_rlm_wins(self):
        big_value = "X" * (_RLM_PROMOTION_DEFAULT_THRESHOLD)
        # Caller already opted out (rlm=None).
        agent_input = {"query": "q", "context": big_value, "rlm": None}
        _maybe_promote_to_rlm("search_agent", agent_input)
        assert agent_input["rlm"] is None  # untouched

        # Caller already opted in with custom params.
        agent_input2 = {
            "query": "q",
            "context": big_value,
            "rlm": {"enabled": True, "max_iterations": 7},
        }
        _maybe_promote_to_rlm("search_agent", agent_input2)
        assert agent_input2["rlm"] == {"enabled": True, "max_iterations": 7}

    def test_canonical_name_lookup_handles_suffix_strip(self):
        big_value = "X" * (_RLM_PROMOTION_DEFAULT_THRESHOLD)
        # Pass without _agent suffix — should still match search_agent.
        agent_input = {"query": "q", "context": big_value}
        _maybe_promote_to_rlm("search", agent_input)
        assert "rlm" in agent_input

    def test_disabled_skips_promotion(self, monkeypatch):
        monkeypatch.setattr(_rlm_promotion, "_promotion_enabled", False)
        big_value = "X" * (_RLM_PROMOTION_DEFAULT_THRESHOLD)
        agent_input = {"query": "q", "context": big_value}
        _maybe_promote_to_rlm("search_agent", agent_input)
        assert "rlm" not in agent_input

    def test_custom_fraction(self, monkeypatch):
        # Tighten the fraction so a smaller payload triggers.
        monkeypatch.setattr(_rlm_promotion, "_promotion_fraction", 0.1)
        # 10% of 50_000 = 5_000 chars; our payload is 6000.
        agent_input = {"query": "q" * 6000}
        _maybe_promote_to_rlm("search_agent", agent_input)
        assert "rlm" in agent_input

    def test_configure_sets_module_state(self, monkeypatch):
        monkeypatch.setattr(_rlm_promotion, "_promotion_enabled", True)
        monkeypatch.setattr(_rlm_promotion, "_promotion_fraction", 0.75)
        configure_rlm_promotion(enabled=False, fraction=0.2)
        assert _rlm_promotion._promotion_enabled is False
        assert _rlm_promotion._promotion_fraction == 0.2

    @pytest.mark.parametrize(
        "agent",
        [
            "search_agent",
            "deep_research_agent",
        ],
    )
    def test_agents_promoted_by_the_size_of_their_payload(self, agent):
        big_value = "X" * (_RLM_PROMOTION_DEFAULT_THRESHOLD)
        agent_input = {"query": "q", "context": big_value}
        _maybe_promote_to_rlm(agent, agent_input)
        assert agent_input.get("rlm", {}).get("enabled") is True


PROMOTED = {"enabled": True, "auto_detect": True, "context_threshold": 50_000}
MEASURES_ITS_OWN = {
    "enabled": False,
    "auto_detect": True,
    "context_threshold": 37_500,
}


class TestPromotedContext:
    """The cutoff is 37,500 characters: 75% of the 50,000 threshold."""

    @pytest.fixture(autouse=True)
    def _shipped_knobs(self, monkeypatch):
        monkeypatch.setattr(_rlm_promotion, "_promotion_enabled", True)
        monkeypatch.setattr(_rlm_promotion, "_promotion_fraction", 0.75)

    @staticmethod
    def _hits(chars: int) -> list:
        """One hit whose ``str`` is ``chars`` characters long."""
        hits = [{"t": ""}]
        hits[0]["t"] = "x" * (chars - len(str(hits)))
        assert len(str(hits)) == chars
        return hits

    def test_found_items_at_the_cutoff_set_rlm_and_keep_the_rest(self):
        hits = self._hits(37_499)
        context = {"tenant_id": "acme:prod", "search_results": hits}

        promoted = promoted_context("deep_research_agent", "q", context)

        assert promoted == {
            "tenant_id": "acme:prod",
            "search_results": hits,
            "rlm": PROMOTED,
        }
        assert context == {"tenant_id": "acme:prod", "search_results": hits}

    def test_found_items_one_character_under_the_cutoff_are_left(self):
        context = {"search_results": self._hits(37_498)}
        assert promoted_context("deep_research_agent", "q", context) is context

    @pytest.mark.parametrize("agent", ["detailed_report_agent", "coding_agent"])
    @pytest.mark.parametrize("chars", [20, 60_000])
    def test_an_agent_that_measures_its_text_is_handed_the_cutoff_whatever_the_size(
        self, chars, agent
    ):
        hits = self._hits(chars)
        context = {"tenant_id": "acme:prod", "search_results": hits}

        assert promoted_context(agent, "q", context) == {
            "tenant_id": "acme:prod",
            "search_results": hits,
            "rlm": MEASURES_ITS_OWN,
        }
        assert context == {"tenant_id": "acme:prod", "search_results": hits}

    @pytest.mark.parametrize("agent", ["detailed_report_agent", "coding_agent"])
    def test_the_cutoff_such_an_agent_is_handed_follows_the_fraction(
        self, monkeypatch, agent
    ):
        monkeypatch.setattr(_rlm_promotion, "_promotion_fraction", 0.1)
        assert promoted_context(agent, "q", {})["rlm"] == {
            **MEASURES_ITS_OWN,
            "context_threshold": 5_000,
        }

    def test_the_found_items_are_measured_once_however_often_they_are_handed(self):
        """A step is handed its hits as hits, as documents and as text."""
        hits = self._hits(20_000)
        context = {
            "search_results": hits,
            "documents": [{"label": "t", "content": hits[0]["t"]}],
            "text": hits[0]["t"],
            "task": "q",
        }
        assert promoted_context("deep_research_agent", "q", context) is context

    @pytest.mark.parametrize("named", [None, {"enabled": False}, {"enabled": True}])
    @pytest.mark.parametrize(
        "agent", ["deep_research_agent", "detailed_report_agent", "coding_agent"]
    )
    def test_a_context_that_names_its_own_rlm_is_left(self, agent, named):
        context = {"search_results": self._hits(60_000), "rlm": named}
        assert promoted_context(agent, "q", context) is context

    def test_an_agent_with_no_rlm_input_is_left(self):
        context = {"search_results": self._hits(60_000)}
        assert promoted_context("text_analysis_agent", "q", context) is context

    def test_promotion_switched_off_leaves_the_context(self, monkeypatch):
        monkeypatch.setattr(_rlm_promotion, "_promotion_enabled", False)
        context = {"search_results": self._hits(60_000)}
        assert promoted_context("detailed_report_agent", "q", context) is context
