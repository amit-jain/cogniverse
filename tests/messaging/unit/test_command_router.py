"""Unit tests for command routing."""

import re
from pathlib import Path

import cogniverse_messaging
import pytest
from cogniverse_messaging.command_router import parse_message

from tests.utils.shipped_agents import SHIPPED_ROUTE_AGENTS


def _route_agents_named(source: str) -> list:
    """Each shipped agent a route goes to that ``source`` names, in name order."""
    return [
        agent
        for agent in SHIPPED_ROUTE_AGENTS
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(agent)}(?![A-Za-z0-9_])", source)
    ]


class TestCommandParsing:
    def test_plain_text_routes_to_gateway_agent(self):
        result = parse_message(text="Show me videos of cats")
        assert result.agent_name == "gateway_agent"
        assert result.query == "Show me videos of cats"
        assert not result.is_command
        assert (result.route, result.answer) == (None, None)

    def test_search_command(self):
        result = parse_message(text="/search machine learning tutorials")
        assert result.agent_name == "gateway_agent"
        assert (result.route, result.answer) == ({"form": "raw_results"}, "never")
        assert result.query == "machine learning tutorials"
        assert result.is_command

    def test_summarize_command(self):
        result = parse_message(text="/summarize latest AI research")
        assert result.agent_name == "gateway_agent"
        assert (result.route, result.answer) == ({"form": "summary"}, None)
        assert result.query == "latest AI research"

    def test_report_command(self):
        result = parse_message(text="/report quarterly trends")
        assert result.agent_name == "gateway_agent"
        assert (result.route, result.answer) == ({"form": "detailed_report"}, None)
        assert result.query == "quarterly trends"

    def test_research_command(self):
        result = parse_message(text="/research deep learning architectures")
        assert result.agent_name == "deep_research_agent"
        assert result.query == "deep learning architectures"
        assert (result.route, result.answer) == (None, None)

    def test_code_command(self):
        result = parse_message(text="/code embedding generation")
        assert result.agent_name == "coding_agent"
        assert result.query == "embedding generation"
        assert (result.route, result.answer) == (None, None)

    def test_help_command(self):
        result = parse_message(text="/help")
        assert result.is_help
        assert result.is_command

    def test_start_with_token(self):
        result = parse_message(text="/start abc123def456")
        assert result.is_registration
        assert result.registration_token == "abc123def456"

    def test_start_without_token(self):
        result = parse_message(text="/start")
        assert result.is_registration
        assert result.registration_token is None

    def test_empty_command_shows_help(self):
        result = parse_message(text="/search")
        assert result.is_help

    def test_photo_routes_to_image_search(self):
        # A photo is matched by its own content, so the gateway is told its
        # source is the tenant's images and its reply their hits.
        result = parse_message(has_photo=True, photo_file_id="AgACAgIAAxk")
        assert result.agent_name == "gateway_agent"
        assert (result.route, result.answer) == (
            {"source": "image", "form": "raw_results"},
            "never",
        )
        assert result.query == "Find visually similar images"
        assert result.has_media
        assert result.media_type == "photo"
        assert result.media_file_id == "AgACAgIAAxk"

    def test_video_routes_to_search(self):
        result = parse_message(has_video=True, video_file_id="BAACAgIAAxk")
        assert result.agent_name == "gateway_agent"
        assert (result.route, result.answer) == (
            {"source": "video", "form": "raw_results"},
            "never",
        )
        assert result.query == "Find similar video content"
        assert result.has_media
        assert result.media_type == "video"
        assert result.media_file_id == "BAACAgIAAxk"

    def test_photo_with_caption(self):
        result = parse_message(
            text="Find similar scenes",
            has_photo=True,
            photo_file_id="AgACAgIAAxk",
        )
        assert result.agent_name == "gateway_agent"
        assert (result.route, result.answer) == (
            {"source": "image", "form": "raw_results"},
            "never",
        )
        assert result.query == "Find similar scenes"
        assert result.has_media

    def test_a_command_in_a_caption_does_not_change_what_an_upload_fixes(self):
        result = parse_message(
            text="/summarize the harbour", has_video=True, video_file_id="BAACAgIAAxk"
        )
        assert (result.agent_name, result.query, result.route, result.answer) == (
            "gateway_agent",
            "/summarize the harbour",
            {"source": "video", "form": "raw_results"},
            "never",
        )

    @pytest.mark.parametrize("command", ["/search", "/summarize", "/report"])
    def test_a_form_command_without_a_query_shows_help(self, command):
        result = parse_message(text=command)
        assert (result.is_help, result.query, result.route, result.answer) == (
            True,
            "",
            None,
            None,
        )

    def test_empty_text(self):
        result = parse_message(text="")
        assert result.agent_name == "gateway_agent"
        assert result.query == ""

    def test_none_text(self):
        result = parse_message(text=None)
        assert result.agent_name == "gateway_agent"

    def test_wiki_save(self):
        result = parse_message(text="/wiki save")
        assert result.is_wiki
        assert result.is_command
        assert result.wiki_subcommand == "save"
        assert result.query == ""

    def test_wiki_search(self):
        result = parse_message(text="/wiki search machine learning")
        assert result.is_wiki
        assert result.is_command
        assert result.wiki_subcommand == "search"
        assert result.query == "machine learning"

    def test_wiki_topic(self):
        result = parse_message(text="/wiki topic transformers")
        assert result.is_wiki
        assert result.is_command
        assert result.wiki_subcommand == "topic"
        assert result.query == "transformers"

    def test_wiki_index(self):
        result = parse_message(text="/wiki index")
        assert result.is_wiki
        assert result.is_command
        assert result.wiki_subcommand == "index"
        assert result.query == ""

    def test_instructions_set(self):
        result = parse_message(text="/instructions set Always respond in bullet points")
        assert result.is_instructions
        assert result.is_command
        assert result.instructions_subcommand == "set"
        assert result.query == "Always respond in bullet points"

    def test_instructions_show(self):
        result = parse_message(text="/instructions show")
        assert result.is_instructions
        assert result.is_command
        assert result.instructions_subcommand == "show"
        assert result.query == ""

    def test_memories_list(self):
        result = parse_message(text="/memories list")
        assert result.is_memories
        assert result.is_command
        assert result.memories_subcommand == "list"
        assert result.query == ""

    def test_memories_clear_strategies(self):
        result = parse_message(text="/memories clear strategies")
        assert result.is_memories
        assert result.is_command
        assert result.memories_subcommand == "clear"
        assert result.query == "strategies"

    def test_jobs_list(self):
        result = parse_message(text="/jobs list")
        assert result.is_jobs
        assert result.is_command
        assert result.jobs_subcommand == "list"
        assert result.query == ""

    def test_jobs_create(self):
        result = parse_message(text='/jobs create "0 9 * * 1" search for new AI papers')
        assert result.is_jobs
        assert result.is_command
        assert result.jobs_subcommand == "create"
        assert result.query == '"0 9 * * 1" search for new AI papers'

    def test_jobs_delete(self):
        result = parse_message(text="/jobs delete abc12345")
        assert result.is_jobs
        assert result.is_command
        assert result.jobs_subcommand == "delete"
        assert result.query == "abc12345"

    def test_jobs_no_subcommand(self):
        result = parse_message(text="/jobs")
        assert result.is_jobs
        assert result.is_command
        assert result.jobs_subcommand == ""
        assert result.query == ""


@pytest.mark.unit
@pytest.mark.ci_fast
class TestCommandTokenMatching:
    """Commands match on the exact first token with any @botname suffix
    stripped — Telegram appends the suffix in group chats, and a prefix
    match bled it into the query and misrouted near-miss commands."""

    def test_botname_suffix_stripped_from_agent_command(self):
        parsed = parse_message(text="/search@my_bot cats playing")
        assert parsed.agent_name == "gateway_agent"
        assert (parsed.route, parsed.answer) == ({"form": "raw_results"}, "never")
        assert parsed.query == "cats playing"

    def test_botname_suffix_stripped_from_family_command(self):
        parsed = parse_message(text="/wiki@my_bot search embeddings")
        assert parsed.is_wiki
        assert parsed.wiki_subcommand == "search"
        assert parsed.query == "embeddings"

    def test_botname_suffix_stripped_from_start(self):
        parsed = parse_message(text="/start@my_bot tok123")
        assert parsed.is_registration
        assert parsed.registration_token == "tok123"

    def test_prefix_collision_routes_to_gateway(self):
        parsed = parse_message(text="/codebase scan for bugs")
        assert parsed.agent_name == "gateway_agent"
        assert not parsed.is_command
        assert parsed.query == "/codebase scan for bugs"

    def test_wiki_prefix_collision_routes_to_gateway(self):
        parsed = parse_message(text="/wikipedia lookup")
        assert not parsed.is_wiki
        assert parsed.agent_name == "gateway_agent"

    def test_command_matching_is_case_insensitive(self):
        parsed = parse_message(text="/Search cats")
        assert parsed.agent_name == "gateway_agent"
        assert (parsed.route, parsed.answer) == ({"form": "raw_results"}, "never")
        assert parsed.query == "cats"

    def test_help_with_botname(self):
        parsed = parse_message(text="/help@my_bot")
        assert parsed.is_help


@pytest.mark.unit
@pytest.mark.ci_fast
class TestNoRouteAgentIsNamed:
    """The gateway picks the agent of a route from the registry, so the
    messaging package names none of them."""

    def test_the_detector_finds_a_named_route_agent_and_no_longer_name(self):
        assert _route_agents_named(
            'AGENT_COMMANDS = {"/search": "search_agent", '
            '"/research": "deep_research_agent"}\n'
            "agent_name = 'image_search_agent'  # summarizer_agents\n"
        ) == ["image_search_agent", "search_agent"]
        assert _route_agents_named('{"/research": "deep_research_agent"}') == []

    def test_no_messaging_module_names_an_agent_a_route_goes_to(self):
        package = Path(cogniverse_messaging.__file__).parent
        modules = sorted(package.rglob("*.py"))

        assert [path.name for path in modules] == [
            "__init__.py",
            "command_router.py",
            "gateway.py",
            "runtime_client.py",
            "telegram_handler.py",
        ]
        assert {
            path.name: _route_agents_named(path.read_text()) for path in modules
        } == {path.name: [] for path in modules}
