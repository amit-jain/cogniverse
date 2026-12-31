"""Unit tests for Telegram message formatting and chunking."""

import pytest
from cogniverse_messaging.telegram_handler import (
    MAX_MESSAGE_LENGTH,
    _format_results,
    chunk_message,
    format_agent_response,
    format_help,
    format_invalid_token,
    format_registration_required,
    format_registration_success,
)

from cogniverse_runtime.harness_turn import extract_answer_text
from tests.fixtures.gateway_replies import (
    CODE_FAILED,
    VIDEO_HITS,
    WIKI_FOUND,
    WIKI_FOUND_NOTHING,
    WIKI_TIMED_OUT,
    gateway_notes_and_code_reply,
    gateway_search_reply,
)


class TestResponseFormatting:
    def test_formats_simple_message(self):
        response = {"status": "success", "message": "Found 3 results"}
        chunks = format_agent_response(response)
        assert len(chunks) == 1
        assert "Found 3 results" in chunks[0]

    def test_formats_error(self):
        response = {"status": "error", "message": "Agent timed out"}
        chunks = format_agent_response(response)
        assert "Error:" in chunks[0]

    def test_formats_warming(self):
        response = {
            "status": "warming",
            "message": "runtime warming up, try again: ReadTimeout after 0.1s",
        }
        chunks = format_agent_response(response)
        assert chunks == ["Runtime is warming up, try again shortly."]

    def test_formats_results(self):
        response = {
            "status": "success",
            "message": "Search complete",
            "results": [
                {
                    "video_title": "ML Tutorial",
                    "score": 0.95,
                    "segment_description": "Deep learning basics",
                },
                {"video_title": "AI Overview", "score": 0.8},
            ],
            "results_count": 2,
        }
        chunks = format_agent_response(response)
        text = chunks[0]
        assert "1. ML Tutorial" in text
        assert "2. AI Overview" in text
        assert chunks == [
            "Search complete\n\n"
            "1. ML Tutorial (0.95)\n   Deep learning basics\n"
            "2. AI Overview (0.80)"
        ]

    def test_limits_results_shown(self):
        results = [
            {"video_title": f"Video {i}", "score": 0.9 - i * 0.1} for i in range(10)
        ]
        response = {
            "status": "success",
            "message": "Found many",
            "results": results,
            "results_count": 10,
        }
        chunks = format_agent_response(response)
        full_text = " ".join(chunks)
        assert "Showing 5 of 10" in full_text

    def test_empty_response(self):
        chunks = format_agent_response({})
        assert chunks == ["No results found."]


class TestMessageChunking:
    def test_short_message_not_chunked(self):
        assert chunk_message("Hello") == ["Hello"]

    def test_long_message_chunked(self):
        text = "x" * 5000
        chunks = chunk_message(text, max_length=4096)
        assert len(chunks) == 2
        assert len(chunks[0]) <= 4096

    def test_chunks_at_newline(self):
        lines = [f"Line {i}" for i in range(500)]
        text = "\n".join(lines)
        chunks = chunk_message(text, max_length=4096)
        for chunk in chunks:
            assert len(chunk) <= 4096

    def test_exact_length_not_chunked(self):
        text = "x" * 4096
        assert chunk_message(text) == [text]


class TestFormattingHelpers:
    def test_help_text(self):
        text = format_help()
        assert "/search" in text
        assert "/summarize" in text
        assert "/report" in text

    def test_registration_success(self):
        text = format_registration_success("acme:alice")
        assert "acme:alice" in text
        assert "/help" in text

    def test_registration_required(self):
        text = format_registration_required()
        assert "/start" in text
        assert "invite token" in text

    def test_invalid_token(self):
        text = format_invalid_token()
        assert "Invalid" in text or "expired" in text


class TestFormatResults:
    def test_malformed_score_does_not_drop_result(self):
        out = _format_results(
            [{"title": "Safety Clip", "score": "high", "description": "hard hats"}]
        )
        assert "1. Safety Clip" in out
        assert "hard hats" in out
        assert "%" not in out
        assert out == "1. Safety Clip\n   hard hats"

    def test_numeric_score_renders_as_the_backend_value(self):
        """A score is the backend's relevance on its own scale (a ColPali
        MaxSim sum, a hybrid closeness plus BM25), not a fraction."""
        out = _format_results(
            [{"title": "Clip", "score": 0.85}, {"title": "Talk", "score": 14.826}]
        )
        assert out == "1. Clip (0.85)\n2. Talk (14.83)"

    def test_public_shaped_hits_read_their_title_and_description_from_metadata(
        self,
    ):
        assert _format_results(VIDEO_HITS) == (
            "1. cluster_networking_talk.mp4 (14.83)\n"
            "   A speaker points at a diagram of pods joined by a virtual bridge.\n"
            "2. cni_plugins_demo.mp4 (10.39)\n"
            "   A terminal lists the Calico pods in the kube-system namespace."
        )

    def test_a_hit_field_on_the_hit_wins_over_its_metadata(self):
        out = _format_results(
            [
                {
                    "title": "Shown title",
                    "description": "Shown description",
                    "metadata": {
                        "title": "Hidden title",
                        "description": "Hidden description",
                    },
                }
            ]
        )
        assert out == "1. Shown title\n   Shown description"


GATEWAY_VIDEO_REPLY = (
    "Found 2 results for 'how do pods talk to each other'\n"
    "\n"
    "1. cluster_networking_talk.mp4 (14.83)\n"
    "   A speaker points at a diagram of pods joined by a virtual bridge.\n"
    "2. cni_plugins_demo.mp4 (10.39)\n"
    "   A terminal lists the Calico pods in the kube-system namespace."
)


@pytest.mark.unit
@pytest.mark.ci_fast
class TestWikiBesideTheResults:
    """A search routed to another source carries the tenant's wiki pages
    beside its own hits; the reply lists them after the hits."""

    def test_wiki_pages_follow_the_hits(self):
        assert format_agent_response(gateway_search_reply(WIKI_FOUND)) == [
            "Found 2 results for 'how do pods talk to each other'\n"
            "\n"
            "1. cluster_networking_talk.mp4 (14.83)\n"
            "   A speaker points at a diagram of pods joined by a virtual bridge.\n"
            "2. cni_plugins_demo.mp4 (10.39)\n"
            "   A terminal lists the Calico pods in the kube-system namespace.\n"
            "\n"
            "From the wiki:\n"
            "1. Pod networking (2.37)\n"
            "2. Session — which CNI plugin do we run (1.90)"
        ]

    def test_a_degraded_wiki_search_names_its_reason(self):
        assert format_agent_response(gateway_search_reply(WIKI_TIMED_OUT)) == [
            f"{GATEWAY_VIDEO_REPLY}\n\n"
            "From the wiki: unavailable (wiki search timed out after 4 s)"
        ]

    def test_a_reply_without_a_wiki_block_reads_as_its_hits(self):
        assert format_agent_response(gateway_search_reply()) == [GATEWAY_VIDEO_REPLY]

    def test_a_wiki_search_that_found_nothing_adds_nothing(self):
        assert format_agent_response(gateway_search_reply(WIKI_FOUND_NOTHING)) == [
            GATEWAY_VIDEO_REPLY
        ]

    def test_an_off_type_wiki_block_degrades_to_no_section(self):
        reply = gateway_search_reply()
        reply["wiki"] = ["not", "a", "block"]
        assert format_agent_response(reply) == [GATEWAY_VIDEO_REPLY]


GATEWAY_NOTES_REPLY = (
    "Found 2 documents for 'what port does the web client's server listen on'\n"
    "\n"
    "1. Web Client Notes (1.00)\n"
    "2. Vespa Sizing Notes (0.90)"
)


@pytest.mark.unit
@pytest.mark.ci_fast
class TestNotesAndCodeMerged:
    """A notes search of a tenant that also serves code lists one set of
    results alternating between the two searches, each named by its
    source."""

    def test_each_merged_result_is_named_by_its_source(self):
        assert format_agent_response(gateway_notes_and_code_reply()) == [
            "Found 4 results for 'what port does the web client's server "
            "listen on'\n"
            "\n"
            "1. [document] Web Client Notes (1.00)\n"
            "2. [code] web_server_serve_web_client_1 (8.71)\n"
            "3. [document] Vespa Sizing Notes (0.90)\n"
            "4. [code] vespa_sizing_config_server_jvm_args_1 (6.10)"
        ]

    def test_a_failed_code_search_names_its_reason_after_the_notes(self):
        reply = gateway_notes_and_code_reply(code_degraded=CODE_FAILED)
        assert format_agent_response(reply) == [
            f"{GATEWAY_NOTES_REPLY}\n\nPartial results: {CODE_FAILED}."
        ]

    def test_the_notice_comes_before_the_wiki_section(self):
        reply = gateway_notes_and_code_reply(code_degraded=CODE_FAILED)
        reply["wiki"] = WIKI_TIMED_OUT
        assert format_agent_response(reply) == [
            f"{GATEWAY_NOTES_REPLY}\n\nPartial results: {CODE_FAILED}.\n\n"
            "From the wiki: unavailable (wiki search timed out after 4 s)"
        ]

    def test_every_search_beside_that_did_not_run_is_named(self):
        reply = gateway_notes_and_code_reply(code_degraded=CODE_FAILED)
        reply["searched_with"].append(
            {"source": "audio", "degraded": "audio search timed out after 4 s"}
        )
        assert format_agent_response(reply) == [
            f"{GATEWAY_NOTES_REPLY}\n\nPartial results: {CODE_FAILED}; "
            "audio search timed out after 4 s."
        ]

    def test_an_off_type_searched_with_block_degrades_to_no_notice(self):
        reply = gateway_notes_and_code_reply(code_degraded=CODE_FAILED)
        reply["searched_with"] = "code search failed"
        assert format_agent_response(reply) == [GATEWAY_NOTES_REPLY]


@pytest.mark.unit
@pytest.mark.ci_fast
class TestFormatAgentResponseShapeGuards:
    """One off-type field from an agent degrades that field, never crashes
    the handler — a crash left the Telegram user with no reply at all."""

    def test_results_count_none_falls_back_to_len(self):
        out = format_agent_response(
            {"results": [{"title": "a"}], "results_count": None}
        )
        assert out
        assert "1. a" in out[0]

    def test_results_count_string_falls_back_to_len(self):
        out = format_agent_response(
            {"results": [{"title": "a"}], "results_count": "many"}
        )
        assert out
        assert "Showing" not in " ".join(out)

    def test_non_string_message_is_coerced(self):
        out = format_agent_response({"message": {"answer": "42"}})
        assert out
        assert "42" in out[0]

    def test_non_list_results_treated_as_empty(self):
        out = format_agent_response({"message": "hi", "results": {"weird": True}})
        assert out == ["hi"]

    def test_non_dict_result_entry_skipped(self):
        out = format_agent_response(
            {"results": ["garbage", {"title": "kept"}], "results_count": 2}
        )
        joined = " ".join(out)
        assert "kept" in joined
        assert "garbage" not in joined

    def test_non_string_description_is_coerced(self):
        out = format_agent_response({"results": [{"title": "a", "description": 12345}]})
        assert "12345" in out[0]

    def test_non_dict_response_is_an_error_message(self):
        out = format_agent_response(["not", "a", "dict"])
        assert out == ["Error: agent returned an unexpected response."]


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
MERGED_HITS = (
    "Found 4 results for 'what port does the web client's server listen on'\n"
    "\n"
    "1. [document] Web Client Notes (1.00)\n"
    "2. [code] web_server_serve_web_client_1 (8.71)\n"
    "3. [document] Vespa Sizing Notes (0.90)\n"
    "4. [code] vespa_sizing_config_server_jvm_args_1 (6.10)"
)


def _stamped(**fields) -> dict:
    """The notes-and-code reply with ``fields``, its text stamped under
    ``answer`` the way the dispatcher stamps every reply."""
    reply = gateway_notes_and_code_reply()
    reply.update(fields)
    reply["answer"] = extract_answer_text(reply)
    return reply


@pytest.mark.unit
@pytest.mark.ci_fast
class TestAReplyThatIsMoreThanItsHits:
    """A reply holding a written answer, a deep synthesis or an agent's own
    result reads as the text the runtime stamped under ``answer``; any other
    reply reads as its hits."""

    def test_a_written_answer_reads_with_its_cited_items(self):
        assert format_agent_response(_stamped(written=WRITTEN)) == [
            "The notes give port 8090. [1] The code binds the same port. [1][2]\n"
            "\n"
            "Sources:\n"
            "[1] [document] Web Client Notes\n"
            "[2] [code] Result 2"
        ]

    def test_a_written_answer_names_what_it_left_unanswered_and_the_wiki(self):
        reply = _stamped(
            written={**WRITTEN, "missing": "who chose the port"}, wiki=WIKI_TIMED_OUT
        )
        assert format_agent_response(reply) == [
            "The notes give port 8090. [1] The code binds the same port. [1][2]\n"
            "\n"
            "Sources:\n"
            "[1] [document] Web Client Notes\n"
            "[2] [code] Result 2\n"
            "\n"
            "Not answered: who chose the port\n"
            "\n"
            f"From the wiki: unavailable ({WIKI_TIMED_OUT['degraded']})"
        ]

    def test_a_deep_synthesis_reads_as_its_answer(self):
        reply = _stamped(
            deep_synthesis={"status": "success", "answer": "Port 8090, set in code."}
        )
        assert format_agent_response(reply) == ["Port 8090, set in code."]

    def test_an_agents_own_result_reads_as_its_text_not_its_message(self):
        reply = {
            "status": "success",
            "agent": "summarizer_agent",
            "message": "Generated summary for 'the port'",
            "result": {"summary": "The server listens on port 8090."},
        }
        reply["answer"] = extract_answer_text(reply)
        assert format_agent_response(reply) == ["The server listens on port 8090."]

    def test_a_coding_step_beside_an_unwritten_answer_shows_its_code(self):
        step = {
            "status": "success",
            "agent": "coding_agent",
            "result": {
                "summary": "Completed coding task in 1 iteration(s).",
                "code_changes": [
                    {
                        "file_path": "/tmp/coding_4914305c_oohf_c50/port.py",
                        "content": "PORT = 8090\nprint(PORT)\n",
                        "change_type": "create",
                    }
                ],
            },
        }
        reply = _stamped(
            written={"status": "unanswered", "missing": "code printing the port"},
            plan={
                "steps": [
                    {"agent": "coding_agent", "status": "completed", "reply": step},
                    {
                        "agent": "summarizer_agent",
                        "status": "unavailable",
                        "reason": "no answer within the request's 100 s",
                    },
                ]
            },
        )
        (sent,) = format_agent_response(reply)
        assert sent == reply["answer"]
        assert sent.split("\n\n", 1)[1] == (
            "Not found by the searches: code printing the port\n"
            "\n"
            "coding_agent: Completed coding task in 1 iteration(s).\n"
            "\n"
            "port.py:\n"
            "```py\n"
            "PORT = 8090\n"
            "print(PORT)\n"
            "```\n"
            "\n"
            "summarizer_agent: unavailable (no answer within the request's 100 s)"
        )

    def test_a_plan_no_agent_took_a_step_of_keeps_the_numbered_list(self):
        reply = _stamped(plan={"status": "planned", "steps": []})
        assert format_agent_response(reply) == [MERGED_HITS]

    def test_a_long_answer_is_sent_in_pieces_that_join_back_to_it(self):
        text = "\n".join(f"Sentence {n} about the port. [1]" for n in range(400))
        reply = _stamped(written={**WRITTEN, "text": text})
        chunks = format_agent_response(reply)
        assert [len(chunk) <= MAX_MESSAGE_LENGTH for chunk in chunks] == [True] * 4
        assert "\n".join(chunks) == reply["answer"]

    def test_an_answer_that_could_not_be_written_is_named_after_the_hits(self):
        reply = _stamped(
            written={"status": "unavailable", "reason": "the writer timed out"}
        )
        assert format_agent_response(reply) == [
            f"{MERGED_HITS}\n\nWritten answer: unavailable (the writer timed out)"
        ]

    def test_hits_that_answered_nothing_name_what_is_missing(self):
        reply = _stamped(
            written={"status": "unanswered", "missing": "who chose the port"}
        )
        assert format_agent_response(reply) == [
            f"{MERGED_HITS}\n\nNot answered: who chose the port"
        ]

    def test_a_deep_synthesis_that_gave_no_answer_is_named_after_the_hits(self):
        reply = _stamped(
            deep_synthesis={"status": "unavailable", "reason": "rate limited"}
        )
        assert format_agent_response(reply) == [
            f"{MERGED_HITS}\n\nDeep synthesis: unavailable (rate limited)"
        ]

    def test_a_reply_of_hits_alone_keeps_its_numbered_list(self):
        assert format_agent_response(_stamped()) == [MERGED_HITS]

    @pytest.mark.parametrize("answer", [None, "", "   ", 7, ["x"]])
    def test_a_written_reply_with_no_stamped_text_falls_back_to_its_hits(self, answer):
        reply = _stamped(written=WRITTEN)
        reply["answer"] = answer
        assert format_agent_response(reply) == [MERGED_HITS]

    @pytest.mark.parametrize("field", ["written", "deep_synthesis"])
    def test_an_off_type_block_degrades_to_the_hits(self, field):
        reply = _stamped()
        reply[field] = "written"
        assert format_agent_response(reply) == [MERGED_HITS]
