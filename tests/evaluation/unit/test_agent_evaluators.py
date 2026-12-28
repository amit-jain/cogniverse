"""Per-agent-type span evaluator registry.

One registry entry per agent type: a judge-prompt builder (LLM-scored quality,
used by QualityMonitor's live eval) plus structural evaluators (no LLM, used by
the online span-eval cycle). Pins:

- every agent type has a registry entry (search/summary/report/gateway/routing/
  query_enhancement/entity_extraction/profile_selection);
- the four pre-existing judge prompts are byte-identical after moving into the
  registry;
- routing confidence calibration reads confidence from the canonical
  ``output.value`` JSON the gateway actually writes (it used to read a
  ``attributes.routing`` attribute that the emitter never sets, so every span
  scored the 0.5 default), with the legacy attribute still honored;
- the new structural evaluators score synthetic spans to exact values.
"""

from __future__ import annotations

import json
from unittest.mock import Mock

import pytest

from cogniverse_evaluation.evaluators.agent_evaluators import (
    AGENT_EVALUATORS,
    CITATION_CHECK,
    AgentEvaluator,
    StructuralEvalResult,
    build_entity_extraction_judge_prompt,
    build_profile_selection_judge_prompt,
    build_query_enhancement_judge_prompt,
    build_report_judge_prompt,
    build_routing_judge_prompt,
    build_search_judge_prompt,
    build_summary_judge_prompt,
    get_agent_evaluator,
)
from cogniverse_foundation.telemetry.span_contract import search_result_row

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


ALL_AGENT_TYPES = {
    "search",
    "summary",
    "report",
    "gateway",
    "routing",
    "query_enhancement",
    "entity_extraction",
    "profile_selection",
    "cited_answer",
    "answer_addition",
}

# Agent types whose live score is read from the recorded output, by the
# structural evaluator named; every other type is scored by the judge.
RECORDED_SCORE_TYPES = {
    "cited_answer": "citation_check",
    "answer_addition": "citation_check",
}


def _routing_span(
    *,
    confidence=None,
    legacy_confidence=None,
    status="OK",
    parent="parent-1",
    chosen="search_agent",
):
    """Raw Phoenix-row shape: dotted attribute columns, output.value JSON."""
    output = {}
    if chosen is not None:
        output["chosen_agent"] = chosen
    if confidence is not None:
        output["confidence"] = confidence
    span = {
        "context.span_id": "span-1",
        "status_code": status,
        "attributes.output.value": json.dumps(output),
        "attributes.input.value": "find cat videos",
    }
    if parent is not None:
        span["parent_id"] = parent
    if legacy_confidence is not None:
        span["attributes.routing"] = {"confidence": legacy_confidence}
    return span


class TestRegistryCoverage:
    def test_registry_covers_every_agent_type(self):
        assert set(AGENT_EVALUATORS) == ALL_AGENT_TYPES

    def test_get_agent_evaluator_unknown_returns_none(self):
        assert get_agent_evaluator("nonexistent") is None

    def test_every_entry_is_scored_by_a_judge_or_from_its_recorded_output(self):
        assert {
            agent_type: entry.agent_type
            for agent_type, entry in AGENT_EVALUATORS.items()
        } == {agent_type: agent_type for agent_type in ALL_AGENT_TYPES}
        assert {
            agent_type: entry.recorded_score
            for agent_type, entry in AGENT_EVALUATORS.items()
            if entry.recorded_score is not None
        } == RECORDED_SCORE_TYPES
        assert {
            agent_type
            for agent_type, entry in AGENT_EVALUATORS.items()
            if callable(entry.judge_prompt) and callable(entry.extract_judge_payload)
        } == ALL_AGENT_TYPES - set(RECORDED_SCORE_TYPES)
        assert {
            agent_type
            for agent_type, entry in AGENT_EVALUATORS.items()
            if entry.judge_prompt is None and entry.extract_judge_payload is None
        } == set(RECORDED_SCORE_TYPES)

    def test_quality_monitor_agent_types_align_with_registry(self):
        from cogniverse_runtime.quality_monitor import (
            SPAN_NAME_BY_AGENT,
            AgentType,
        )

        assert {a.value for a in AgentType} == ALL_AGENT_TYPES
        for agent_type in AgentType:
            entry = get_agent_evaluator(agent_type.value)
            assert SPAN_NAME_BY_AGENT[agent_type] == entry.span_name

    def test_new_agent_types_map_to_domain_span_names(self):
        from cogniverse_runtime.quality_monitor import (
            SPAN_NAME_BY_AGENT,
            AgentType,
        )

        assert SPAN_NAME_BY_AGENT[AgentType.ROUTING] == "cogniverse.routing"
        assert (
            SPAN_NAME_BY_AGENT[AgentType.QUERY_ENHANCEMENT]
            == "cogniverse.query_enhancement"
        )
        assert (
            SPAN_NAME_BY_AGENT[AgentType.ENTITY_EXTRACTION]
            == "cogniverse.entity_extraction"
        )
        assert (
            SPAN_NAME_BY_AGENT[AgentType.PROFILE_SELECTION]
            == "cogniverse.profile_selection"
        )


class TestLegacyJudgePromptsUnchanged:
    """The judge prompts are the contract — pin them exactly."""

    def test_search_prompt_shows_each_result_by_title_and_text(self):
        rows = [
            search_result_row(
                {
                    "document_id": "178d_seg_7",
                    "score": 7.83,
                    "metadata": {
                        "source_id": "178d",
                        "source_title": "v_-HpCLXdtcas.mkv",
                        "segment_description": (
                            "This video frame captures a man performing a "
                            "weightlifting exercise indoors."
                        ),
                        "audio_transcript": "That'd do. More power! Not bad.",
                    },
                }
            ),
            search_result_row({"id": "wiki_index_qp_mixed", "score": 3.83}),
        ]
        expected = (
            "Query: clean and jerk\n\n"
            "Search Results:\n"
            "  1. v_-HpCLXdtcas.mkv\n"
            "     This video frame captures a man performing a weightlifting "
            "exercise indoors. That'd do. More power! Not bad.\n"
            "  2. wiki_index_qp_mixed\n"
            "     (no text)\n\n"
            "Rate the relevance of these search results to the query. "
            "Consider: Are the results topically relevant? Is the ranking order "
            "sensible? Would a user find these results helpful?\n"
            "Score: X/10"
        )
        assert build_search_judge_prompt("clean and jerk", rows) == expected

    def test_search_prompt_refuses_a_result_with_no_title_or_id(self):
        rows = [
            {"id": "d1", "content": "a"},
            {"score": 0.4, "content": "b"},
        ]

        with pytest.raises(ValueError) as raised:
            build_search_judge_prompt("q", rows)

        assert str(raised.value) == (
            "search result 2 has no title or id: {'score': 0.4, 'content': 'b'}"
        )

    def test_search_prompt_shows_five_results_and_the_start_of_each_text(self):
        words = " ".join(f"w{n:03d}" for n in range(400))
        rows = [
            search_result_row({"id": f"d{n}", "score": 1.0, "content": words})
            for n in range(1, 8)
        ]

        shown = build_search_judge_prompt("q", rows).split("\n")[3:13]

        assert shown == [
            line
            for n in range(1, 6)
            for line in (f"  {n}. d{n}", f"     {words[:1500]}")
        ]
        assert (len(words), len(words[:1500])) == (1999, 1500)

    def test_summary_prompt_exact(self):
        expected = (
            "Original Query: cats\n\n"
            "Generated Summary:\nA summary.\n\n"
            "Rate the quality of this summary. Consider: Is it accurate? "
            "Is it concise? Does it address the query? Is it coherent?\n"
            "Score: X/10"
        )
        assert build_summary_judge_prompt("cats", "A summary.") == expected

    def test_report_prompt_truncates_at_2000(self):
        long_report = "r" * 3000
        prompt = build_report_judge_prompt("cats", long_report)
        assert "r" * 2000 in prompt
        assert "r" * 2001 not in prompt

    def test_routing_prompt_exact(self):
        routing = {"chosen_agent": "search_agent", "confidence": 0.9}
        expected = (
            "Query: cats\n\n"
            f"Routing Decision: {json.dumps(routing, default=str)}\n\n"
            "Rate the routing decision. Consider: Was the right agent selected? "
            "Is the confidence calibrated? Does the workflow make sense for "
            "this query type?\n"
            "Score: X/10"
        )
        assert build_routing_judge_prompt("cats", routing) == expected


class TestRoutingStructuralEvaluators:
    def test_confidence_read_from_canonical_output_value(self):
        """The gateway writes confidence inside output.value JSON; the
        calibration evaluator must read it there — not default to 0.5."""
        entry = get_agent_evaluator("routing")
        span = _routing_span(confidence=0.9)

        results = {r.evaluator_name: r for r in entry.structural_evaluations(span)}
        cal = results["confidence_calibration"]

        assert cal.score == pytest.approx(0.9)
        assert cal.label == "well_calibrated"

    def test_confidence_falls_back_to_legacy_attribute(self):
        entry = get_agent_evaluator("routing")
        span = _routing_span(confidence=None, legacy_confidence="high")

        results = {r.evaluator_name: r for r in entry.structural_evaluations(span)}

        assert results["confidence_calibration"].score == pytest.approx(0.9)

    def test_confidence_missing_everywhere_defaults(self):
        entry = get_agent_evaluator("routing")
        span = _routing_span(confidence=None)

        results = {r.evaluator_name: r for r in entry.structural_evaluations(span)}

        assert results["confidence_calibration"].score == pytest.approx(0.5)

    def test_failed_span_inverts_calibration(self):
        entry = get_agent_evaluator("routing")
        span = _routing_span(confidence=0.9, status="ERROR")

        results = {r.evaluator_name: r for r in entry.structural_evaluations(span)}
        cal = results["confidence_calibration"]

        assert cal.score == pytest.approx(0.1)
        assert cal.label == "poorly_calibrated"

    def test_routing_outcome_success(self):
        entry = get_agent_evaluator("routing")
        span = _routing_span(confidence=0.9)

        results = {r.evaluator_name: r for r in entry.structural_evaluations(span)}
        outcome = results["routing_outcome"]

        assert outcome.score == pytest.approx(1.0)
        assert outcome.label == "success"

    def test_routing_outcome_no_parent_is_ambiguous(self):
        entry = get_agent_evaluator("routing")
        span = _routing_span(confidence=0.9, parent=None)

        results = {r.evaluator_name: r for r in entry.structural_evaluations(span)}
        outcome = results["routing_outcome"]

        assert outcome.score == pytest.approx(0.5)
        assert outcome.label == "ambiguous"

    def test_online_evaluator_scores_canonical_confidence(self):
        """End-to-end through OnlineEvaluator — the path the span-eval cycle
        uses. Before the fix this returned the 0.5 default for every real
        gateway span."""
        from cogniverse_runtime.online_evaluator import OnlineEvaluator

        ev = OnlineEvaluator(provider=Mock(), project_name="p")
        out = ev._eval_confidence_calibration(_routing_span(confidence=0.9), "s1")

        assert out.score == pytest.approx(0.9)
        assert out.label == "well_calibrated"


class TestQueryEnhancementEvaluator:
    def _span(self, original, enhanced, confidence=0.8, variants=2):
        return {
            "context.span_id": "qe-1",
            "status_code": "OK",
            "attributes.input.value": original,
            "attributes.output.value": json.dumps(
                {
                    "enhanced_query": enhanced,
                    "variant_count": variants,
                    "confidence": confidence,
                }
            ),
        }

    def test_identity_enhancement_scores_zero(self):
        entry = get_agent_evaluator("query_enhancement")
        span = self._span("find cats", "find cats")

        results = {r.evaluator_name: r for r in entry.structural_evaluations(span)}
        effect = results["enhancement_effect"]

        assert effect.score == pytest.approx(0.0)
        assert effect.label == "no_enhancement"

    def test_changed_query_scores_module_confidence(self):
        entry = get_agent_evaluator("query_enhancement")
        span = self._span("find cats", "find domestic cat videos", confidence=0.8)

        results = {r.evaluator_name: r for r in entry.structural_evaluations(span)}
        effect = results["enhancement_effect"]

        assert effect.score == pytest.approx(0.8)
        assert effect.label == "enhanced"

    def test_judge_prompt_carries_both_queries(self):
        prompt = build_query_enhancement_judge_prompt(
            "find cats", {"enhanced_query": "find domestic cats", "variant_count": 3}
        )
        assert "Original Query: find cats" in prompt
        assert "Enhanced Query: find domestic cats" in prompt
        assert "Variants Produced: 3" in prompt
        assert "Score: X/10" in prompt


class TestEntityExtractionEvaluator:
    def _span(self, query, entities, relationships=()):
        return {
            "context.span_id": "ee-1",
            "status_code": "OK",
            "attributes.input.value": query,
            "attributes.output.value": json.dumps(
                {
                    "entities": list(entities),
                    "relationships": list(relationships),
                    "entity_count": len(entities),
                    "relationship_count": len(relationships),
                }
            ),
        }

    def test_zero_entities_on_substantive_text_scores_zero(self):
        entry = get_agent_evaluator("entity_extraction")
        span = self._span("show me the eiffel tower at night", [])

        results = {r.evaluator_name: r for r in entry.structural_evaluations(span)}
        yield_result = results["extraction_yield"]

        assert yield_result.score == pytest.approx(0.0)
        assert yield_result.label == "no_entities"

    def test_entities_present_scores_one(self):
        entry = get_agent_evaluator("entity_extraction")
        span = self._span(
            "show me the eiffel tower at night",
            [{"text": "eiffel tower", "type": "PLACE"}],
        )

        results = {r.evaluator_name: r for r in entry.structural_evaluations(span)}

        assert results["extraction_yield"].score == pytest.approx(1.0)
        assert results["extraction_yield"].label == "extracted"

    def test_trivial_text_with_no_entities_is_neutral(self):
        entry = get_agent_evaluator("entity_extraction")
        span = self._span("hi", [])

        results = {r.evaluator_name: r for r in entry.structural_evaluations(span)}

        assert results["extraction_yield"].score == pytest.approx(0.5)
        assert results["extraction_yield"].label == "trivial_text"

    def test_judge_prompt_carries_text_and_entities(self):
        prompt = build_entity_extraction_judge_prompt(
            "the eiffel tower", {"entities": [{"text": "eiffel tower"}]}
        )
        assert "Source Text: the eiffel tower" in prompt
        assert "eiffel tower" in prompt
        assert "Score: X/10" in prompt


class TestProfileSelectionEvaluator:
    def _span(self, profile, confidence, status="OK"):
        output = {"modality": "video", "intent": "search", "confidence": confidence}
        if profile is not None:
            output["selected_profile"] = profile
        return {
            "context.span_id": "ps-1",
            "status_code": status,
            "attributes.input.value": "find cat videos",
            "attributes.output.value": json.dumps(output),
        }

    def test_confident_selection_on_ok_span_scores_confidence(self):
        entry = get_agent_evaluator("profile_selection")
        span = self._span("video_embeddinggemma2_sv_chunk_30s", 0.9)

        results = {r.evaluator_name: r for r in entry.structural_evaluations(span)}
        cal = results["profile_confidence_calibration"]

        assert cal.score == pytest.approx(0.9)
        assert cal.label == "well_calibrated"

    def test_missing_profile_scores_zero(self):
        entry = get_agent_evaluator("profile_selection")
        span = self._span(None, 0.9)

        results = {r.evaluator_name: r for r in entry.structural_evaluations(span)}
        cal = results["profile_confidence_calibration"]

        assert cal.score == pytest.approx(0.0)
        assert cal.label == "no_profile"

    def test_judge_prompt_carries_selection(self):
        prompt = build_profile_selection_judge_prompt(
            "find cat videos",
            {"selected_profile": "video_colpali", "modality": "video", "intent": "s"},
        )
        assert "Selected Profile: video_colpali" in prompt
        assert "Score: X/10" in prompt


REJECTED = "a sentence cites no item: 'Who filmed them is not in the items.'"


def _writer_output(check):
    output = {
        "items": ["[1] video: Snow day - A man shovels snow."],
        "sentences": [{"text": "A man shovels snow.", "cites": [1]}],
        "text": "A man shovels snow. [1]",
        "missing": "",
    }
    if check is not None:
        output["check"] = check
    return output


def _addition_output(check, so_far: str = "stands") -> dict:
    """What an answer addition span records."""
    output = {
        "answer_so_far": ["Ana Ruiz filmed the day clip."],
        "lacking": "who filmed the night clip",
        "items": ["[1] document: Credits - Night clip filmed by Bo Lind."],
        "sentences": [{"text": "Bo Lind filmed the night clip.", "cites": [1]}],
        "text": "Bo Lind filmed the night clip. [1]",
        "missing": "",
        "so_far": so_far,
    }
    if check is not None:
        output["check"] = check
    return output


class TestAnswerAdditionEvaluator:
    def test_the_entry_scores_the_addition_span_from_its_recorded_check(self):
        from cogniverse_foundation.telemetry.config import SPAN_NAME_ANSWER_ADDITION

        entry = get_agent_evaluator("answer_addition")
        assert (
            entry.span_name,
            entry.recorded_score,
            sorted(entry.structural),
            entry.judge_prompt,
        ) == (SPAN_NAME_ANSWER_ADDITION, CITATION_CHECK, [CITATION_CHECK], None)
        assert SPAN_NAME_ANSWER_ADDITION == "cogniverse.answer_addition"

    @pytest.mark.parametrize("so_far", ["stands", "contradicted"])
    def test_an_accepted_addition_scores_one(self, so_far):
        entry = get_agent_evaluator("answer_addition")
        assert entry.score_recorded_output(
            _addition_output("accepted", so_far)
        ) == StructuralEvalResult(
            evaluator_name="citation_check",
            score=1.0,
            label="accepted",
            explanation="accepted",
        )

    def test_a_rejected_addition_scores_zero_and_keeps_the_reason(self):
        entry = get_agent_evaluator("answer_addition")
        assert entry.score_recorded_output(
            _addition_output(REJECTED)
        ) == StructuralEvalResult(
            evaluator_name="citation_check",
            score=0.0,
            label="rejected",
            explanation=REJECTED,
        )

    def test_an_addition_without_a_check_raises(self):
        entry = get_agent_evaluator("answer_addition")
        with pytest.raises(ValueError) as raised:
            entry.score_recorded_output(_addition_output(None))

        assert str(raised.value) == "the cited answer span records no check"


class TestCitedAnswerEvaluator:
    def test_the_entry_scores_the_writers_span_from_its_recorded_check(self):
        from cogniverse_foundation.telemetry.config import SPAN_NAME_CITED_ANSWER

        entry = get_agent_evaluator("cited_answer")
        assert (entry.span_name, entry.recorded_score, sorted(entry.structural)) == (
            SPAN_NAME_CITED_ANSWER,
            CITATION_CHECK,
            [CITATION_CHECK],
        )

    def test_an_accepted_answer_scores_one(self):
        from cogniverse_foundation.telemetry.span_contract import (
            CITED_ANSWER_CHECK_ACCEPTED,
        )

        entry = get_agent_evaluator("cited_answer")
        assert entry.score_recorded_output(
            _writer_output(CITED_ANSWER_CHECK_ACCEPTED)
        ) == StructuralEvalResult(
            evaluator_name="citation_check",
            score=1.0,
            label="accepted",
            explanation="accepted",
        )

    def test_a_rejected_answer_scores_zero_and_keeps_the_reason(self):
        entry = get_agent_evaluator("cited_answer")
        assert entry.score_recorded_output(
            _writer_output(REJECTED)
        ) == StructuralEvalResult(
            evaluator_name="citation_check",
            score=0.0,
            label="rejected",
            explanation=REJECTED,
        )

    @pytest.mark.parametrize(
        "output", [_writer_output(None), _writer_output(""), "text", None, []]
    )
    def test_an_output_without_a_check_raises(self, output):
        entry = get_agent_evaluator("cited_answer")
        with pytest.raises(ValueError) as raised:
            entry.score_recorded_output(output)

        assert str(raised.value) == "the cited answer span records no check"

    def test_the_raw_span_row_scores_the_same_through_the_structural_path(self):
        entry = get_agent_evaluator("cited_answer")
        row = {
            "context.span_id": "span-1",
            "attributes.input.value": "who filmed the snow clips",
            "attributes.output.value": json.dumps(_writer_output(REJECTED)),
        }
        assert entry.structural_evaluations(row) == [
            StructuralEvalResult(
                evaluator_name="citation_check",
                score=0.0,
                label="rejected",
                explanation=REJECTED,
            )
        ]

    def test_a_judged_entry_has_no_recorded_score_to_read(self):
        with pytest.raises(ValueError) as raised:
            get_agent_evaluator("summary").score_recorded_output("a summary")

        assert str(raised.value) == "summary is scored by a judge"


class TestAnEvaluatorIsJudgedOrRecorded:
    def test_neither_a_judge_nor_a_recorded_score_is_refused(self):
        with pytest.raises(ValueError) as raised:
            AgentEvaluator(
                agent_type="x", span_name="cogniverse.x", served_by="x_agent"
            )

        assert str(raised.value) == (
            "x: an evaluator needs a judge prompt with its payload extractor, "
            "or a recorded score"
        )

    def test_a_judge_prompt_without_its_payload_extractor_is_refused(self):
        with pytest.raises(ValueError) as raised:
            AgentEvaluator(
                agent_type="x",
                span_name="cogniverse.x",
                served_by="x_agent",
                judge_prompt=lambda q, p: q,
            )

        assert str(raised.value) == (
            "x: an evaluator needs a judge prompt with its payload extractor, "
            "or a recorded score"
        )

    def test_a_recorded_score_beside_a_judge_is_refused(self):
        with pytest.raises(ValueError) as raised:
            AgentEvaluator(
                agent_type="x",
                span_name="cogniverse.x",
                served_by="x_agent",
                judge_prompt=lambda q, p: q,
                extract_judge_payload=lambda a, o: o,
                structural={"s": lambda span, io: None},
                recorded_score="s",
            )

        assert str(raised.value) == (
            "x: an evaluator with a recorded score takes no judge"
        )

    def test_a_recorded_score_that_names_no_structural_evaluator_is_refused(self):
        with pytest.raises(ValueError) as raised:
            AgentEvaluator(
                agent_type="x",
                span_name="cogniverse.x",
                served_by="x_agent",
                structural={"s": lambda span, io: None},
                recorded_score="t",
            )

        assert str(raised.value) == (
            "x: recorded score 't' is not one of its structural evaluators ['s']"
        )


class TestQualityMonitorDispatchesThroughRegistry:
    """QM's live judging routes every agent type through the registry —
    extraction parity for the legacy four, coverage for the new four."""

    def _monitor(self, judge):
        from cogniverse_runtime.quality_monitor import QualityMonitor

        monitor = QualityMonitor(
            tenant_id="t",
            runtime_url="http://r",
            phoenix_http_endpoint="http://p",
            llm_base_url="http://l",
            llm_model="m",
            golden_dataset_path="/nonexistent.json",
        )
        monitor._llm_judge = judge

        async def _no_baseline(agent_type):
            return None

        monitor._get_agent_baseline = _no_baseline
        return monitor

    @pytest.mark.asyncio
    async def test_query_enhancement_span_judged_with_qe_prompt(self):
        import pandas as pd

        from cogniverse_runtime.quality_monitor import AgentType

        captured = {}

        class _Judge:
            async def _call_llm(self, prompt, system_prompt):
                captured["prompt"] = prompt
                return "Score: 8/10"

            def _extract_score_from_response(self, response):
                return 0.8, "ok"

        monitor = self._monitor(_Judge())
        spans_df = pd.DataFrame(
            [
                {
                    "span_id": "qe-1",
                    "attributes": {"query": "find cats"},
                    "outputs": {
                        "results": [],
                        "value": {
                            "enhanced_query": "find domestic cats",
                            "variant_count": 2,
                            "confidence": 0.8,
                        },
                    },
                }
            ]
        )

        result = await monitor._evaluate_agent_spans(
            AgentType.QUERY_ENHANCEMENT, spans_df, None
        )

        assert result.sample_count == 1
        assert result.score == pytest.approx(0.8)
        assert "Enhanced Query: find domestic cats" in captured["prompt"]

    @pytest.mark.asyncio
    async def test_search_span_judged_with_exact_legacy_prompt(self):
        import pandas as pd

        from cogniverse_runtime.quality_monitor import AgentType

        captured = {}

        class _Judge:
            async def _call_llm(self, prompt, system_prompt):
                captured["prompt"] = prompt
                return "Score: 9/10"

            def _extract_score_from_response(self, response):
                return 0.9, "ok"

        monitor = self._monitor(_Judge())
        spans_df = pd.DataFrame(
            [
                {
                    "span_id": "s-1",
                    "attributes": {"query": "cats"},
                    "outputs": {"results": [{"video_id": "v1", "score": 0.9}]},
                }
            ]
        )

        await monitor._evaluate_agent_spans(AgentType.SEARCH, spans_df, None)

        assert captured["prompt"] == build_search_judge_prompt(
            "cats", [{"video_id": "v1", "score": 0.9}]
        )

    @pytest.mark.asyncio
    async def test_written_answers_are_scored_from_their_check_with_no_judge(
        self, caplog
    ):
        import pandas as pd

        from cogniverse_foundation.telemetry.span_contract import (
            CITED_ANSWER_CHECK_ACCEPTED,
        )
        from cogniverse_runtime.quality_monitor import AgentType

        class _Judge:
            calls = 0

            async def _call_llm(self, prompt, system_prompt):
                type(self).calls += 1
                return "Score: 10/10"

            def _extract_score_from_response(self, response):
                return 1.0, "ok"

        monitor = self._monitor(_Judge())
        checks = [CITED_ANSWER_CHECK_ACCEPTED] * 9 + [REJECTED] * 3 + [None]
        spans_df = pd.DataFrame(
            [
                {
                    "span_id": f"answer-{n}",
                    "attributes": {"query": f"request {n}"},
                    "outputs": {"results": [], "value": _writer_output(check)},
                }
                for n, check in enumerate(checks)
            ]
        )

        with caplog.at_level("WARNING", logger="cogniverse_runtime.quality_monitor"):
            result = await monitor._evaluate_agent_spans(
                AgentType.CITED_ANSWER, spans_df, None
            )

        assert _Judge.calls == 0
        assert (result.score, result.sample_count, result.judge_failures) == (
            0.75,
            12,
            [],
        )
        assert result.high_scoring_examples == [
            {
                "query": f"request {n}",
                "agent": "cited_answer",
                "score": 1.0,
                "explanation": "accepted",
                "span_id": f"answer-{n}",
                "output": {
                    "results": [],
                    "value": _writer_output(CITED_ANSWER_CHECK_ACCEPTED),
                },
            }
            for n in range(9)
        ]
        assert result.low_scoring_examples == [
            {
                "query": f"request {n}",
                "agent": "cited_answer",
                "score": 0.0,
                "explanation": REJECTED,
                "span_id": f"answer-{n}",
                "output": {"results": [], "value": _writer_output(REJECTED)},
            }
            for n in range(9, 12)
        ]
        assert [record.getMessage() for record in caplog.records] == [
            "Skipping cited_answer span answer-12: the cited answer span "
            "records no check"
        ]


class TestWhichAgentServesEachScoredType:
    def test_every_scored_type_names_its_serving_agent(self):
        from cogniverse_evaluation.evaluators.agent_evaluators import serving_agent

        assert {
            agent_type: serving_agent(agent_type) for agent_type in AGENT_EVALUATORS
        } == {
            "search": "search_agent",
            "summary": "summarizer_agent",
            "report": "detailed_report_agent",
            "gateway": "gateway_agent",
            "routing": "gateway_agent",
            "query_enhancement": "query_enhancement_agent",
            "entity_extraction": "entity_extraction_agent",
            "profile_selection": "profile_selection_agent",
            "cited_answer": "cited_answer_agent",
            "answer_addition": "cited_answer_agent",
        }

    def test_a_type_no_entry_scores_is_refused(self):
        from cogniverse_evaluation.evaluators.agent_evaluators import serving_agent

        with pytest.raises(ValueError) as refused:
            serving_agent("search_agent")

        assert str(refused.value) == (
            "no agent serves the scored agent type 'search_agent'"
        )
