"""Goldens for the harness turn helpers.

Every dispatch consumer (the wiki auto-file hook, the harness transports)
reads one answer string. These pin that string for each shape a shipped agent
produces, built from the real output types, plus the per-conversation seed and
the OpenAI tool-call conversion.
"""

from __future__ import annotations

import dataclasses
import importlib
import json

import pytest

from cogniverse_runtime.config_loader import ConfigLoader
from cogniverse_runtime.harness_turn import (
    NoAnswerError,
    ToolCallShapeError,
    answer_fields_for,
    derive_request_seed,
    extract_answer_text,
    to_openai_tool_calls,
)
from tests.fixtures.gateway_replies import (
    CODE_FAILED,
    WIKI_FOUND,
    WIKI_FOUND_NOTHING,
    WIKI_TIMED_OUT,
    gateway_notes_and_code_reply,
    gateway_search_reply,
)

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


MERGE_PY = """def merge(ranges):
    merged = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


print(merge([(4, 6), (1, 5)]))
"""
CODED = (
    "Completed coding task in 1 iteration(s).\n\n"
    "merge.py:\n```py\n"
    "def merge(ranges):\n"
    "    merged = []\n"
    "    for start, end in sorted(ranges):\n"
    "        if merged and start <= merged[-1][1]:\n"
    "            merged[-1][1] = max(merged[-1][1], end)\n"
    "        else:\n"
    "            merged.append([start, end])\n"
    "    return merged\n"
    "\n\n"
    "print(merge([(4, 6), (1, 5)]))\n"
    "```"
)


def _coding_reply(content: str, summary: str = CODED.split("\n")[0]) -> dict:
    """The coding agent's dispatch envelope for one file it wrote."""
    from cogniverse_agents.coding_agent import CodingOutput

    output = CodingOutput(
        plan="1. sort 2. merge",
        summary=summary,
        code_changes=[
            {
                "file_path": "/tmp/coding_4914305c_oohf_c50/merge.py",
                "content": content,
                "change_type": "create",
            }
        ],
    )
    return {
        "status": "success",
        "agent": "coding_agent",
        "message": "Coding task complete for 'merge ranges'",
        "result": output.model_dump(),
    }


def _declared_fields(output_type: type) -> list:
    model_fields = getattr(output_type, "model_fields", None)
    if model_fields:
        return list(model_fields)
    if dataclasses.is_dataclass(output_type):
        return [f.name for f in dataclasses.fields(output_type)]
    return []


def _shipped_output_types():
    """(agent, output-class, declared fields) for every agent the runtime can
    load, resolved by the same module convention the dispatcher uses."""
    for agent_name, class_path in sorted(ConfigLoader.AGENT_CLASSES.items()):
        module_path, _ = class_path.split(":")
        module = importlib.import_module(module_path)
        for attr in sorted(dir(module)):
            obj = getattr(module, attr)
            if not isinstance(obj, type):
                continue
            if not (attr.endswith("Output") or attr.endswith("Result")):
                continue
            if getattr(obj, "__module__", None) != module_path:
                continue
            fields = _declared_fields(obj)
            if not fields:
                continue
            yield agent_name, attr, fields


class TestShippedOutputCoverage:
    """The whole map from shipped output type to the fields the extractor
    renders. A new agent, a renamed answer field, or an output type the
    extractor has no rule for shows up as a diff here, naming the type."""

    def test_every_shipped_output_type_maps_to_its_answer_fields(self):
        resolved = {
            (agent, cls): answer_fields_for(fields)
            for agent, cls, fields in _shipped_output_types()
        }
        assert resolved == {
            ("audio_analysis_agent", "AudioResult"): (),
            ("audio_analysis_agent", "AudioSearchOutput"): (),
            ("audio_analysis_agent", "TranscriptionResult"): (),
            ("audit_explanation_agent", "AuditExplanationOutput"): ("explanation",),
            ("citation_tracing_agent", "CitationTracingOutput"): (),
            ("cited_answer_agent", "CitedAnswerOutput"): (),
            ("coding_agent", "CodingOutput"): ("summary",),
            ("coding_agent", "ExecutionResult"): (),
            ("code_search_agent", "SearchOutput"): (),
            (
                "contradiction_reconciliation_agent",
                "ContradictionReconciliationOutput",
            ): (),
            ("cross_tenant_comparison_agent", "CrossTenantComparisonOutput"): (),
            ("deep_research_agent", "DeepResearchOutput"): ("summary",),
            ("detailed_report_agent", "DetailedReportOutput"): (
                "executive_summary",
                "key_findings",
                "recommendations",
                "detailed_findings",
            ),
            ("detailed_report_agent", "ReportResult"): (
                "executive_summary",
                "key_findings",
                "recommendations",
                "detailed_findings",
            ),
            ("document_agent", "DocumentResult"): (),
            ("document_agent", "DocumentSearchOutput"): (),
            ("entity_extraction_agent", "EntityExtractionOutput"): (),
            ("federated_query_agent", "FederatedQueryOutput"): ("summary",),
            ("gateway_agent", "GatewayOutput"): (),
            ("image_search_agent", "ImageResult"): (),
            ("image_search_agent", "ImageSearchOutput"): (),
            ("kg_traversal_agent", "KGTraversalOutput"): ("summary",),
            ("knowledge_summarization_agent", "KnowledgeSummarizationOutput"): (
                "summary",
            ),
            ("multi_document_synthesis_agent", "MultiDocSynthesisOutput"): ("answer",),
            ("profile_selection_agent", "ProfileSelectionOutput"): (),
            ("query_enhancement_agent", "QueryEnhancementOutput"): (),
            ("search_agent", "SearchOutput"): (),
            ("search_plan_agent", "SearchPlanOutput"): (),
            ("summarizer_agent", "SummarizerOutput"): ("summary",),
            ("summarizer_agent", "SummaryResult"): ("summary",),
            ("wiki_search_agent", "SearchOutput"): (),
            ("temporal_reasoning_agent", "TemporalReasoningOutput"): ("summary",),
        }

    def test_types_without_a_declared_answer_field_render_from_the_envelope(self):
        """The () entries above are not "unrenderable": their dispatch envelope
        carries the text (message + hits) or renders as structured JSON. Pin
        that for the search family, which is every () entry that ships hits."""
        from cogniverse_agents.image_search_agent import ImageResult, ImageSearchOutput

        hit = ImageResult(
            image_id="img_7",
            image_url="s3://bucket/img_7.jpg",
            title="Red bike on a wall",
            relevance_score=0.5,
        )
        output = ImageSearchOutput(results=[hit], count=1)
        envelope = {
            "status": "success",
            "agent": "image_search_agent",
            "message": "Found 1 images for 'red bike'",
            "results_count": output.count,
            "results": [r.model_dump() for r in output.results],
        }
        assert extract_answer_text(envelope) == (
            "Found 1 images for 'red bike'\n- Red bike on a wall"
        )


class TestAnswerGoldens:
    def test_nested_result_payload_coding_envelope(self):
        from cogniverse_agents.coding_agent import CodingOutput

        output = CodingOutput(
            plan="1. rename the field 2. rerun the suite",
            summary="Renamed the field and reran the suite.",
            iterations_used=1,
        )
        envelope = {
            "status": "success",
            "agent": "coding_agent",
            "message": "Coding task complete for 'rename the field'",
            "result": output.model_dump(),
        }
        assert extract_answer_text(envelope) == "Renamed the field and reran the suite."

    def test_a_coding_result_reads_as_its_summary_and_the_code_it_wrote(self):
        assert extract_answer_text(_coding_reply(MERGE_PY)) == CODED

    def test_a_coding_step_beside_a_written_answer_shows_the_code_it_wrote(self):
        reply = {
            "status": "success",
            "agent": "gateway_agent",
            "message": "Found 1 results for 'merge ranges'",
            "results": [{"title": "Ranges"}],
            "written": {
                "status": "written",
                "text": "Ranges are half open. [1]",
                "sources": [{"n": 1, "source": "document", "title": "Ranges"}],
            },
            "plan": {
                "steps": [
                    {
                        "agent": "coding_agent",
                        "status": "completed",
                        "reply": _coding_reply(MERGE_PY),
                    }
                ]
            },
        }
        assert extract_answer_text(reply) == (
            "Ranges are half open. [1]\n\nSources:\n[1] [document] Ranges\n\n"
            f"coding_agent: {CODED}"
        )

    @pytest.mark.parametrize(
        "steps, line",
        [
            ([("coding_agent", "completed")], "Not found by the searches"),
            (
                [("summarizer_agent", "unavailable"), ("coding_agent", "completed")],
                "Not found by the searches",
            ),
            ([("coding_agent", "unavailable")], "Not answered"),
            ([], "Not answered"),
        ],
    )
    @pytest.mark.parametrize("written_part", [False, True])
    def test_what_the_hits_lack_is_unanswered_only_when_no_step_completed(
        self, steps, line, written_part
    ):
        """The writer reads the hits, never what a step made: once a step
        completed, what it reports missing is missing from the hits."""
        written = {"status": "unanswered", "missing": "code merging ranges"}
        before = "Found 1 results for 'merge ranges'\n- Ranges"
        if written_part:
            written = {
                "status": "written",
                "text": "Ranges are half open. [1]",
                "sources": [{"n": 1, "source": "document", "title": "Ranges"}],
                "missing": "code merging ranges",
            }
            before = "Ranges are half open. [1]\n\nSources:\n[1] [document] Ranges"
        reply = {
            "status": "success",
            "agent": "gateway_agent",
            "message": "Found 1 results for 'merge ranges'",
            "results": [{"title": "Ranges"}],
            "written": written,
            "plan": {
                "steps": [
                    {"agent": agent, "status": status, "reply": _coding_reply(MERGE_PY)}
                    if status == "completed"
                    else {"agent": agent, "status": status, "reason": "timed out"}
                    for agent, status in steps
                ]
            },
        }
        made = [
            f"{agent}: {CODED}"
            if status == "completed"
            else f"{agent}: unavailable (timed out)"
            for agent, status in steps
        ]
        assert extract_answer_text(reply) == "\n\n".join(
            [before, f"{line}: code merging ranges", *made]
        )

    @pytest.mark.parametrize("wrote", [True, False])
    def test_a_coding_step_that_failed_shows_the_last_program_it_wrote(self, wrote):
        failed = _coding_reply(MERGE_PY)
        if not wrote:
            failed["result"]["code_changes"] = []
        reply = {
            "status": "success",
            "agent": "gateway_agent",
            "message": "No results found for 'merge ranges'",
            "results": [],
            "plan": {
                "steps": [
                    {
                        "agent": "coding_agent",
                        "status": "unavailable",
                        "reason": "RuntimeError: Coding task failed",
                        "reply": failed,
                    }
                ]
            },
        }
        files = CODED.split("\n\n", 1)[1]
        assert extract_answer_text(reply) == (
            "No results found for 'merge ranges'\n\n"
            "coding_agent: unavailable (RuntimeError: Coding task failed)"
            + (f"\n\nThe last program it wrote:\n\n{files}" if wrote else "")
        )

    def test_code_holding_a_fence_is_fenced_by_a_longer_one(self):
        content = 'DOC = """\n```\nmerge([])\n```\n"""\n'
        assert extract_answer_text(_coding_reply(content)) == (
            "Completed coding task in 1 iteration(s).\n\n"
            'merge.py:\n````py\nDOC = """\n```\nmerge([])\n```\n"""\n````'
        )

    def test_a_failed_coding_step_shows_its_last_code_after_the_failure(self):
        reply = _coding_reply("print(\n", summary="Coding task failed: SyntaxError")
        assert extract_answer_text(reply) == (
            "Coding task failed: SyntaxError\n\nmerge.py:\n```py\nprint(\n```"
        )

    def test_flat_model_dump_with_a_declared_answer_field(self):
        from cogniverse_agents.multi_document_synthesis_agent import (
            MultiDocSynthesisOutput,
        )

        output = MultiDocSynthesisOutput(
            answer="Both filings name the same supplier.",
            citation_refs=[{"memory_id": "mem-1"}, {"memory_id": "mem-2"}],
        )
        envelope = {
            "status": "success",
            "agent": "multi_document_synthesis_agent",
            **output.model_dump(),
        }
        assert extract_answer_text(envelope) == "Both filings name the same supplier."

    def test_flat_model_dump_without_text_renders_the_payload(self):
        from cogniverse_agents.citation_tracing_agent import CitationTracingOutput

        output = CitationTracingOutput(root_memory_id="mem-1")
        envelope = {
            "status": "success",
            "agent": "citation_tracing_agent",
            **output.model_dump(),
        }
        assert extract_answer_text(envelope) == json.dumps(
            output.model_dump(), sort_keys=True, default=str
        )

    def test_entity_extraction_reads_as_a_sentence(self):
        """A live entity run: every entity by name and type, then each
        relationship, never the payload as JSON."""
        from cogniverse_agents.entity_extraction_agent import (
            Entity,
            EntityExtractionOutput,
            Relationship,
        )

        output = EntityExtractionOutput(
            query="Daenerys burned the castle at King's Landing, shown on HBO GO.",
            entities=[
                Entity(text="Daenerys", type="PERSON"),
                Entity(text="castle", type="CONCEPT"),
                Entity(text="King's Landing", type="PLACE"),
                Entity(text="HBO GO", type="ORGANIZATION"),
            ],
            relationships=[
                Relationship(
                    subject="Daenerys", relation="burn", object="castle", confidence=0.8
                ),
                Relationship(
                    subject="Daenerys",
                    relation="at",
                    object="King's Landing",
                    confidence=0.7,
                ),
            ],
            entity_count=4,
            has_entities=True,
            dominant_types=["PERSON", "CONCEPT", "PLACE"],
            path_used="dspy",
        )
        envelope = {
            "status": "success",
            "agent": "entity_extraction_agent",
            **output.model_dump(),
        }
        assert extract_answer_text(envelope) == (
            "Found 4 entities: Daenerys (person), castle (concept), "
            "King's Landing (place), HBO GO (organization). "
            "Relationships: Daenerys burn castle; Daenerys at King's Landing."
        )

    def test_no_entities_reads_as_a_sentence(self):
        from cogniverse_agents.entity_extraction_agent import EntityExtractionOutput

        output = EntityExtractionOutput(query="hello there", entity_count=0)
        envelope = {
            "status": "success",
            "agent": "entity_extraction_agent",
            **output.model_dump(),
        }
        assert extract_answer_text(envelope) == "Found no entities."

    @pytest.mark.parametrize(
        ("original", "enhanced", "reply"),
        [
            (
                "fire castle video",
                "burning castle video footage",
                'Enhanced "fire castle video" to "burning castle video footage".',
            ),
            (
                "fire castle video",
                "fire castle video",
                'Kept the query as asked: "fire castle video".',
            ),
        ],
    )
    def test_query_enhancement_reads_as_a_sentence(self, original, enhanced, reply):
        from cogniverse_agents.query_enhancement_agent import QueryEnhancementOutput

        output = QueryEnhancementOutput(
            original_query=original,
            enhanced_query=enhanced,
            expansion_terms=["footage"],
            query_variants=[enhanced],
            confidence=0.8,
            path_used="lm",
        )
        envelope = {
            "status": "success",
            "agent": "query_enhancement_agent",
            **output.model_dump(),
        }
        assert extract_answer_text(envelope) == reply

    def test_profile_selection_reads_as_a_sentence(self):
        from cogniverse_agents.profile_selection_agent import ProfileSelectionOutput

        output = ProfileSelectionOutput(
            query="Which profile for a video of a burning castle?",
            selected_profile="video_embeddinggemma2_sv_chunk_30s",
            confidence=0.95,
            reasoning="Video search over frames.",
            query_intent="video_search",
            modality="video",
        )
        envelope = {
            "status": "success",
            "agent": "profile_selection_agent",
            **output.model_dump(),
        }
        assert extract_answer_text(envelope) == (
            "Selected profile video_embeddinggemma2_sv_chunk_30s for a video search "
            "(confidence 0.95)."
        )

    def test_detailed_report_joins_what_was_written_and_what_was_counted(self):
        from cogniverse_agents.detailed_report_agent import DetailedReportOutput

        output = DetailedReportOutput(
            executive_summary="Throughput fell 12% after the June rollout.",
            key_findings=["The June log shows batches of 512.", "Retries doubled."],
            detailed_findings=[
                {
                    "category": "Content Analysis",
                    "finding": "Latency p95 doubled on the ingest path",
                    "details": {"total_results": 4},
                    "significance": "high",
                },
                {
                    "category": "Patterns Identified",
                    "finding": "2 patterns detected",
                    "details": ["batching", "retry storm"],
                    "significance": "medium",
                },
            ],
            recommendations=["Roll back the batch size change."],
        )
        envelope = {
            "status": "success",
            "agent": "detailed_report_agent",
            "message": "Generated detailed report for 'throughput'",
            "result": output.model_dump(),
        }
        assert extract_answer_text(envelope) == (
            "Throughput fell 12% after the June rollout.\n\n"
            "Key findings:\n"
            "- The June log shows batches of 512.\n"
            "- Retries doubled.\n\n"
            "Recommendations:\n"
            "- Roll back the batch size change.\n\n"
            "About the results:\n"
            "- Content Analysis: Latency p95 doubled on the ingest path\n"
            "- Patterns Identified: 2 patterns detected"
        )

    def test_summarizer_result(self):
        from cogniverse_agents.summarizer_agent import SummaryResult, ThinkingPhase

        result = SummaryResult(
            summary="The clip shows a cyclist crossing a bridge.",
            key_points=["cyclist", "bridge"],
            visual_insights=["red jersey"],
            confidence_score=0.82,
            thinking_phase=ThinkingPhase(
                key_themes=["cycling"],
                content_categories=["video"],
                relevance_scores={"v_001": 0.9},
                visual_elements=["bridge"],
                reasoning="Two clips share the bridge setting.",
            ),
            metadata={"result_count": 2},
        )
        envelope = {
            "status": "success",
            "agent": "summarizer_agent",
            "message": "Generated summary for 'the clip'",
            "result": dataclasses.asdict(result),
        }
        assert (
            extract_answer_text(envelope)
            == "The clip shows a cyclist crossing a bridge."
        )

    def test_search_envelope_renders_the_hits(self):
        from cogniverse_agents.search_agent import SearchOutput

        output = SearchOutput(
            query="red bikes",
            enhanced_query="red bicycles outdoors",
            results=[
                {
                    "document_id": "v_001",
                    "score": 0.9123,
                    "temporal_info": {"start_time": 12.0, "end_time": 18.5},
                    "metadata": {"title": "Cyclist in a red jersey"},
                },
                {
                    "document_id": "v_002",
                    "score": 0.48,
                    "title": "Red bike leaning on a wall",
                },
            ],
            total_results=2,
        )
        envelope = {
            "status": "success",
            "agent": "search_agent",
            "message": f"Found {output.total_results} results for '{output.query}'",
            "results_count": output.total_results,
            "results": output.results,
            "profile": "video_embeddinggemma2_sv_chunk_30s",
            "search_mode": "hybrid",
        }
        assert extract_answer_text(envelope) == (
            "Found 2 results for 'red bikes'\n"
            "- Cyclist in a red jersey (0:12–0:18)\n"
            "- Red bike leaning on a wall"
        )

    def test_video_hits_read_by_title_and_time_never_by_document_id(self):
        """Live search hits as the runtime serves them: each line names
        the video and the segment's time range, then the first line of the
        frame's description; no backend document id reaches the reply."""
        hits = [
            {
                "id": "57985f49_seg_3",
                "document_id": "id:content:video_embeddinggemma2_sv_chunk_30s_t_main"
                "::57985f49_seg_3",
                "score": 14.826,
                "metadata": {
                    "video_id": "57985f49",
                    "video_title": "for_bigger_blazes.mp4",
                    "segment_description": "This is a still frame from a video "
                    "displayed on a television screen.\n\n**Objects and Scene "
                    "Setting:**\nA burning castle.",
                    "audio_transcript": "Dracarys.",
                },
                "temporal_info": {"start_time": 5.880875, "end_time": 6.880875},
            },
            {
                "id": "2bcd2065_seg_3",
                "document_id": "id:content:video_embeddinggemma2_sv_chunk_30s_t_main"
                "::2bcd2065_seg_3",
                "score": 10.388,
                "metadata": {
                    "video_id": "2bcd2065",
                    "source_title": "v_-nl4G-00PtA.mp4",
                    "segment_description": "A medium close-up of a young man "
                    + "standing in a brightly lit kitchen " * 8,
                },
                "temporal_info": {"start_time": 66, "end_time": 67},
            },
            {
                "id": "dd95bb38_seg_0",
                "document_id": "id:content:video_embeddinggemma2_sv_chunk_30s_t_main"
                "::dd95bb38_seg_0",
                "score": 9.129,
                "metadata": {"video_id": "dd95bb38"},
                "temporal_info": {"start_time": 0.0, "end_time": 1.0},
            },
        ]
        envelope = {
            "status": "success",
            "agent": "search_agent",
            "message": "Found 3 results for 'videos of a burning castle'",
            "results_count": 3,
            "results": hits,
        }
        assert extract_answer_text(envelope) == (
            "Found 3 results for 'videos of a burning castle'\n"
            "- for_bigger_blazes.mp4 (0:05–0:06): This is a still frame from a "
            "video displayed on a television screen.\n"
            "- v_-nl4G-00PtA.mp4 (1:06–1:07): A medium close-up of a young man "
            "standing in a brightly lit kitchen standing in a brightly lit "
            "kitchen standing in a brightly lit kitchen standing in a brightly "
            "lit kitchen standing in a brightly lit…\n"
            "- Result 3 (0:00–0:01)"
        )

    def test_gateway_wrapper_unwraps_the_downstream_answer(self):
        from cogniverse_agents.summarizer_agent import SummaryResult, ThinkingPhase

        downstream = {
            "status": "success",
            "agent": "summarizer_agent",
            "message": "Generated summary for 'the clip'",
            "result": dataclasses.asdict(
                SummaryResult(
                    summary="A cyclist crosses a bridge at dusk.",
                    key_points=[],
                    visual_insights=[],
                    confidence_score=0.5,
                    thinking_phase=ThinkingPhase(
                        key_themes=[],
                        content_categories=[],
                        relevance_scores={},
                        visual_elements=[],
                        reasoning="",
                    ),
                    metadata={},
                )
            ),
        }
        envelope = dict(downstream)
        envelope["agent"] = "gateway_agent"
        envelope["downstream_result"] = downstream
        envelope["gateway"] = {"complexity": "simple", "routed_to": "summarizer_agent"}
        assert extract_answer_text(envelope) == "A cyclist crosses a bridge at dusk."


VIDEO_ANSWER = (
    "Found 2 results for 'how do pods talk to each other'\n"
    "- cluster_networking_talk.mp4 (1:15–1:21): A speaker points at a diagram "
    "of pods joined by a virtual bridge.\n"
    "- cni_plugins_demo.mp4 (0:00–0:06): A terminal lists the Calico pods in "
    "the kube-system namespace."
)


class TestWikiBesideTheResults:
    """A search routed to another source carries the tenant's wiki pages
    beside its own hits; the answer lists them after the hits."""

    def test_wiki_pages_follow_the_hits(self):
        assert extract_answer_text(gateway_search_reply(WIKI_FOUND)) == (
            "Found 2 results for 'how do pods talk to each other'\n"
            "- cluster_networking_talk.mp4 (1:15–1:21): A speaker points at a "
            "diagram of pods joined by a virtual bridge.\n"
            "- cni_plugins_demo.mp4 (0:00–0:06): A terminal lists the Calico "
            "pods in the kube-system namespace.\n"
            "\n"
            "From the wiki:\n"
            "- Pod networking: Every pod gets its own IP address, and pods "
            "reach each other without NAT.\n"
            "- Session — which CNI plugin do we run: We run Calico rather than "
            "Flannel because it enforces network policies."
        )

    def test_a_degraded_wiki_search_names_its_reason(self):
        assert extract_answer_text(gateway_search_reply(WIKI_TIMED_OUT)) == (
            f"{VIDEO_ANSWER}\n\nFrom the wiki: unavailable "
            "(wiki search timed out after 4 s)"
        )

    def test_a_reply_without_a_wiki_block_reads_as_its_hits(self):
        assert extract_answer_text(gateway_search_reply()) == VIDEO_ANSWER

    def test_a_wiki_search_that_found_nothing_adds_nothing(self):
        reply = gateway_search_reply(WIKI_FOUND_NOTHING)
        assert extract_answer_text(reply) == VIDEO_ANSWER

    def test_the_stamped_answer_reads_back_with_one_wiki_section(self):
        """The dispatcher stamps the answer onto the reply and every later
        consumer reads it back from there: the wiki section appears once."""
        reply = gateway_search_reply({"degraded": "wiki search failed: HTTP 503"})
        reply["answer"] = extract_answer_text(reply)
        assert extract_answer_text(reply) == (
            f"{VIDEO_ANSWER}\n\nFrom the wiki: unavailable "
            "(wiki search failed: HTTP 503)"
        )


NOTES_ANSWER = (
    "Found 2 documents for 'what port does the web client's server listen on'\n"
    "- Web Client Notes: Web Client Notes. The web client's server listens on "
    "port 8090 behind the ingress.\n"
    "- Vespa Sizing Notes: Vespa Sizing Notes. The Vespa config server is given "
    "a two gigabyte heap."
)


class TestNotesAndCodeMerged:
    """A notes search of a tenant that also serves code reads as one list
    whose hits alternate between the two searches, each named by its
    source."""

    def test_the_merged_hits_read_in_order_after_their_source(self):
        assert extract_answer_text(gateway_notes_and_code_reply()) == (
            "Found 4 results for 'what port does the web client's server "
            "listen on'\n"
            "- [document] Web Client Notes: Web Client Notes. The web client's "
            "server listens on port 8090 behind the ingress.\n"
            "- [code] serve_web_client\n"
            "- [document] Vespa Sizing Notes: Vespa Sizing Notes. The Vespa "
            "config server is given a two gigabyte heap.\n"
            "- [code] config_server_jvm_args"
        )

    def test_a_failed_code_search_names_its_reason_after_the_notes(self):
        reply = gateway_notes_and_code_reply(code_degraded=CODE_FAILED)
        assert extract_answer_text(reply) == (
            f"{NOTES_ANSWER}\n\nPartial results: {CODE_FAILED}."
        )

    def test_the_notice_comes_before_the_wiki_section(self):
        reply = gateway_notes_and_code_reply(code_degraded=CODE_FAILED)
        reply["wiki"] = WIKI_TIMED_OUT
        assert extract_answer_text(reply) == (
            f"{NOTES_ANSWER}\n\nPartial results: {CODE_FAILED}.\n\n"
            "From the wiki: unavailable (wiki search timed out after 4 s)"
        )

    def test_every_search_beside_that_did_not_run_is_named(self):
        reply = gateway_notes_and_code_reply(code_degraded=CODE_FAILED)
        reply["searched_with"].append(
            {"source": "audio", "degraded": "audio search timed out after 4 s"}
        )
        assert extract_answer_text(reply) == (
            f"{NOTES_ANSWER}\n\nPartial results: {CODE_FAILED}; "
            "audio search timed out after 4 s."
        )

    def test_the_stamped_answer_reads_back_unchanged(self):
        reply = gateway_notes_and_code_reply(code_degraded=CODE_FAILED)
        reply["answer"] = extract_answer_text(reply)
        assert extract_answer_text(reply) == (
            f"{NOTES_ANSWER}\n\nPartial results: {CODE_FAILED}."
        )


WRITTEN = {
    "status": "written",
    "text": "The notes give port 8090. [1] The code binds the same port. [1][2]",
    "sentences": [
        {"text": "The notes give port 8090.", "cites": [1]},
        {"text": "The code binds the same port.", "cites": [1, 2]},
    ],
    "sources": [
        {"n": 1, "source": "document", "id": "port_notes", "title": "Web Client Notes"},
        {"n": 2, "source": "code", "id": "serve_1", "title": ""},
    ],
    "missing": "",
}
WRITTEN_ANSWER = (
    "The notes give port 8090. [1] The code binds the same port. [1][2]\n"
    "\n"
    "Sources:\n"
    "[1] [document] Web Client Notes\n"
    "[2] [code] Result 2"
)


class TestAWrittenAnswer:
    """A reply whose request wanted an answer written from its hits reads as
    that answer and the items it cites, not as the hit list."""

    def test_the_answer_reads_with_its_cited_items(self):
        reply = gateway_notes_and_code_reply()
        reply["written"] = WRITTEN
        assert extract_answer_text(reply) == WRITTEN_ANSWER

    def test_the_unanswered_part_is_named_after_the_sources(self):
        reply = gateway_notes_and_code_reply()
        reply["written"] = {**WRITTEN, "missing": "who chose the port"}
        assert extract_answer_text(reply) == (
            f"{WRITTEN_ANSWER}\n\nNot answered: who chose the port"
        )

    def test_the_wiki_section_follows_the_answer(self):
        reply = gateway_notes_and_code_reply()
        reply["written"] = WRITTEN
        reply["wiki"] = WIKI_TIMED_OUT
        assert extract_answer_text(reply) == (
            f"{WRITTEN_ANSWER}\n\n"
            "From the wiki: unavailable (wiki search timed out after 4 s)"
        )

    def test_an_answer_that_was_not_written_is_named_after_the_hits(self):
        reply = gateway_notes_and_code_reply(code_degraded=CODE_FAILED)
        reply["written"] = {
            "status": "unavailable",
            "reason": "no answer within 30 s",
        }
        assert extract_answer_text(reply) == (
            f"{NOTES_ANSWER}\n\n"
            "Written answer: unavailable (no answer within 30 s)\n\n"
            f"Partial results: {CODE_FAILED}."
        )

    def test_hits_that_answered_nothing_name_what_is_missing(self):
        reply = gateway_notes_and_code_reply(code_degraded=CODE_FAILED)
        reply["written"] = {"status": "unanswered", "missing": "who chose the port"}
        assert extract_answer_text(reply) == (
            f"{NOTES_ANSWER}\n\nNot answered: who chose the port\n\n"
            f"Partial results: {CODE_FAILED}."
        )

    def test_nothing_found_reads_as_the_message(self):
        reply = gateway_notes_and_code_reply()
        reply.update(
            results=[],
            results_count=0,
            message="No results found for 'the port'",
            written={"status": "not_found"},
        )
        reply.pop("downstream_result")
        assert extract_answer_text(reply) == "No results found for 'the port'"

    def test_nothing_an_answer_may_cite_reads_as_the_message(self):
        """The reply states its own hits: with none of them, what its first
        search returned is not shown as found."""
        reply = gateway_notes_and_code_reply()
        first = reply["downstream_result"]
        assert first["results_count"] == len(first["results"]) == 2
        reply.update(
            results=[],
            results_count=0,
            message="No results found for 'the port'",
            written={"status": "not_found"},
        )
        reply.pop("searched_with")
        assert extract_answer_text(reply) == "No results found for 'the port'"

    def test_the_stamped_answer_reads_back_unchanged(self):
        reply = gateway_notes_and_code_reply()
        reply["written"] = WRITTEN
        reply["answer"] = extract_answer_text(reply)
        assert extract_answer_text(reply) == WRITTEN_ANSWER


class TestErrorEnvelopesAreNotAnswers:
    def test_a2a_error_envelope_raises_naming_the_agent_and_cause(self):
        envelope = {
            "status": "error",
            "error": "SearchBackendError: connection refused",
            "agent": "search_agent",
        }
        with pytest.raises(NoAnswerError) as excinfo:
            extract_answer_text(envelope)
        assert str(excinfo.value) == (
            "agent 'search_agent' reported status=error: "
            "SearchBackendError: connection refused"
        )
        assert excinfo.value.status == "error"

    def test_empty_envelope_raises_naming_its_keys(self):
        with pytest.raises(NoAnswerError) as excinfo:
            extract_answer_text({"status": "success", "agent": "search_agent"})
        assert str(excinfo.value) == (
            "no answer text in result with keys ['agent', 'status']"
        )


class TestRequestSeed:
    SYSTEM = "You are Pi, a coding assistant. Be terse."

    def test_seed_anchors_on_the_first_user_message_not_the_system_prompt(self):
        """Two conversations from one system-prompting client must not share a
        bucket, and the seed of a system-prefixed conversation equals the seed
        of the same first user message with no history."""
        first = derive_request_seed(
            "follow up",
            [
                {"role": "system", "content": self.SYSTEM},
                {"role": "user", "content": "where is the red bike"},
            ],
        )
        second = derive_request_seed(
            "follow up",
            [
                {"role": "system", "content": self.SYSTEM},
                {"role": "user", "content": "summarize the audio"},
            ],
        )
        assert first == "bc261c7719f14682036d23122244d65a"
        assert second == "bccc69b171c72805b7d5cb6877141c23"
        assert first == derive_request_seed("where is the red bike", [])

    def test_seed_is_stable_across_the_turns_of_one_conversation(self):
        turn_one = [
            {"role": "system", "content": self.SYSTEM},
            {"role": "user", "content": "where is the red bike"},
        ]
        turn_three = turn_one + [
            {"role": "assistant", "content": "On the wall in clip v_002."},
            {"role": "user", "content": "and the blue one"},
            {"role": "assistant", "content": "Not in the corpus."},
            {"role": "user", "content": "try again"},
        ]
        seed = derive_request_seed("where is the red bike", turn_one)
        assert derive_request_seed("try again", turn_three) == seed
        assert seed == "bc261c7719f14682036d23122244d65a"

    def test_seed_ignores_per_turn_metadata_on_the_replayed_message(self):
        assert (
            derive_request_seed(
                "try again",
                [
                    {"role": "system", "content": self.SYSTEM},
                    {
                        "role": "user",
                        "content": "where is the red bike",
                        "name": "amit",
                        "id": "msg-88",
                    },
                ],
            )
            == "bc261c7719f14682036d23122244d65a"
        )

    def test_no_history_seeds_from_the_query(self):
        assert (
            derive_request_seed("where is the red bike", [])
            == "bc261c7719f14682036d23122244d65a"
        )
        assert (
            derive_request_seed("summarize the audio", [])
            == "bccc69b171c72805b7d5cb6877141c23"
        )


class TestOpenAIToolCalls:
    def test_conversion_golden(self):
        assert to_openai_tool_calls(
            [
                {
                    "id": "call_1",
                    "name": "read_file",
                    "arguments": {"path": "libs/a.py"},
                },
                {"id": "call_2", "name": "list_dir"},
            ]
        ) == [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "read_file",
                    "arguments": '{"path": "libs/a.py"}',
                },
            },
            {
                "id": "call_2",
                "type": "function",
                "function": {"name": "list_dir", "arguments": "{}"},
            },
        ]

    def test_missing_key_names_the_index_and_the_key(self):
        with pytest.raises(ToolCallShapeError) as excinfo:
            to_openai_tool_calls(
                [
                    {"id": "call_1", "name": "read_file"},
                    {"id": "call_2", "arguments": {}},
                ]
            )
        assert str(excinfo.value) == (
            "pending_tool_calls[1] is missing 'name'; has ['arguments', 'id']"
        )

    def test_non_mapping_call_names_the_index_and_the_type(self):
        with pytest.raises(ToolCallShapeError) as excinfo:
            to_openai_tool_calls([{"id": "call_1", "name": "read_file"}, "call_2"])
        assert str(excinfo.value) == (
            "pending_tool_calls[1] is str, expected a mapping with 'id' and 'name'"
        )
