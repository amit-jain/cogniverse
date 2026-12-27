"""Unit tests for the gateway dispatch arms.

Verifies that ``MessagingGateway._handle_message`` actually dispatches the
four custom command families (/wiki, /instructions, /memories, /jobs)
through to the runtime_client. Before this fix the parsed flags were
silently dropped and every custom command fell through to the routing
agent — users could see /wiki in the help text but it didn't work.

The tests construct a real ``MessagingGateway`` with a mocked
``runtime_client`` and a mock Telegram ``Update``, parse a command via
``parse_message``, and assert the right runtime_client method was called.
"""

from unittest.mock import AsyncMock, MagicMock, call

import pytest
from cogniverse_messaging.command_router import parse_message
from cogniverse_messaging.gateway import MessagingGateway


@pytest.fixture
def gateway_with_mock_client():
    """Build a MessagingGateway whose runtime_client is fully mocked."""
    g = MessagingGateway(
        bot_token="fake-token",
        runtime_url="http://runtime",
    )
    mock_client = MagicMock()
    # Each CRUD method becomes an AsyncMock returning a simple OK shape.
    mock_client.search_wiki = AsyncMock(return_value={"results": [], "count": 0})
    mock_client.get_wiki_topic = AsyncMock(
        return_value={"slug": "foo", "content": "topic body"}
    )
    mock_client.get_wiki_index = AsyncMock(return_value={"content": "INDEX"})
    # The real WikiManager.lint shape: issues_found (int) + page lists.
    mock_client.lint_wiki = AsyncMock(
        return_value={
            "orphan_pages": [],
            "stale_pages": [],
            "empty_pages": [],
            "total_pages": 3,
            "issues_found": 0,
        }
    )
    mock_client.delete_wiki_topic = AsyncMock(return_value={"status": "deleted"})
    mock_client.set_instructions = AsyncMock(
        return_value={"text": "x", "updated_at": "now"}
    )
    mock_client.get_instructions = AsyncMock(return_value={"text": "current"})
    mock_client.list_memories = AsyncMock(return_value={"memories": [], "count": 5})
    mock_client.clear_memories = AsyncMock(return_value={"status": "cleared"})
    mock_client.list_jobs = AsyncMock(return_value={"jobs": []})
    mock_client.create_job = AsyncMock(
        return_value={
            "job_id": "abc12345",
            "name": "weekly_news",
            "status": "created",
        }
    )
    mock_client.delete_job = AsyncMock(return_value={"status": "deleted"})
    g.runtime_client = mock_client
    return g, mock_client


@pytest.fixture
def mock_update():
    """Build a mock Telegram Update with a recording reply_text."""
    update = MagicMock()
    update.message = MagicMock()
    update.message.reply_text = AsyncMock()
    return update


@pytest.mark.unit
@pytest.mark.ci_fast
class TestWikiDispatch:
    @pytest.mark.asyncio
    async def test_wiki_search_calls_runtime_client(
        self, gateway_with_mock_client, mock_update
    ):
        g, client = gateway_with_mock_client
        parsed = parse_message("/wiki search ColPali")
        assert parsed.is_wiki and parsed.wiki_subcommand == "search"

        await g._handle_wiki_command(mock_update, parsed, "acme")

        client.search_wiki.assert_awaited_once_with(tenant_id="acme", query="ColPali")
        mock_update.message.reply_text.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_wiki_topic_calls_runtime_client(
        self, gateway_with_mock_client, mock_update
    ):
        g, client = gateway_with_mock_client
        parsed = parse_message("/wiki topic foo")

        await g._handle_wiki_command(mock_update, parsed, "acme")

        client.get_wiki_topic.assert_awaited_once_with(tenant_id="acme", slug="foo")

    @pytest.mark.asyncio
    async def test_wiki_index_calls_runtime_client(
        self, gateway_with_mock_client, mock_update
    ):
        g, client = gateway_with_mock_client
        parsed = parse_message("/wiki index")

        await g._handle_wiki_command(mock_update, parsed, "acme")

        client.get_wiki_index.assert_awaited_once_with(tenant_id="acme")

    @pytest.mark.asyncio
    async def test_wiki_lint_calls_runtime_client(
        self, gateway_with_mock_client, mock_update
    ):
        g, client = gateway_with_mock_client
        parsed = parse_message("/wiki lint")

        await g._handle_wiki_command(mock_update, parsed, "acme")

        client.lint_wiki.assert_awaited_once_with(tenant_id="acme")
        # No issues in the default fixture -> "no issues" reply.
        reply = mock_update.message.reply_text.await_args.args[0]
        assert "no issues" in reply.lower()

    @pytest.mark.asyncio
    async def test_wiki_lint_reports_real_issues_in_reply(
        self, gateway_with_mock_client, mock_update
    ):
        """The reply must reflect the real lint report (issues_found + page
        lists), not the missing "issues" key that always read as no issues."""
        g, client = gateway_with_mock_client
        client.lint_wiki = AsyncMock(
            return_value={
                "orphan_pages": ["a", "b"],
                "stale_pages": ["c"],
                "empty_pages": [],
                "total_pages": 5,
                "issues_found": 3,
            }
        )
        parsed = parse_message("/wiki lint")

        await g._handle_wiki_command(mock_update, parsed, "acme")

        reply = mock_update.message.reply_text.await_args.args[0]
        assert "3 issue(s) found" in reply
        assert "2 orphan" in reply
        assert "1 stale" in reply

    @pytest.mark.asyncio
    async def test_wiki_delete_calls_runtime_client(
        self, gateway_with_mock_client, mock_update
    ):
        g, client = gateway_with_mock_client
        parsed = parse_message("/wiki delete foo")

        await g._handle_wiki_command(mock_update, parsed, "acme")

        client.delete_wiki_topic.assert_awaited_once_with(tenant_id="acme", slug="foo")

    @pytest.mark.asyncio
    async def test_wiki_search_without_query_shows_usage(
        self, gateway_with_mock_client, mock_update
    ):
        g, client = gateway_with_mock_client
        parsed = parse_message("/wiki search")

        await g._handle_wiki_command(mock_update, parsed, "acme")

        # Should not call the API with an empty query.
        client.search_wiki.assert_not_awaited()
        mock_update.message.reply_text.assert_awaited_once()
        msg = mock_update.message.reply_text.call_args[0][0]
        assert "Usage" in msg


@pytest.mark.unit
@pytest.mark.ci_fast
class TestInstructionsDispatch:
    @pytest.mark.asyncio
    async def test_instructions_set_calls_runtime_client(
        self, gateway_with_mock_client, mock_update
    ):
        g, client = gateway_with_mock_client
        parsed = parse_message("/instructions set always respond in french")

        await g._handle_instructions_command(mock_update, parsed, "acme")

        client.set_instructions.assert_awaited_once_with(
            tenant_id="acme", text="always respond in french"
        )

    @pytest.mark.asyncio
    async def test_instructions_show_calls_runtime_client(
        self, gateway_with_mock_client, mock_update
    ):
        g, client = gateway_with_mock_client
        parsed = parse_message("/instructions show")

        await g._handle_instructions_command(mock_update, parsed, "acme")

        client.get_instructions.assert_awaited_once_with(tenant_id="acme")

    @pytest.mark.asyncio
    async def test_instructions_set_without_text_shows_usage(
        self, gateway_with_mock_client, mock_update
    ):
        g, client = gateway_with_mock_client
        parsed = parse_message("/instructions set")

        await g._handle_instructions_command(mock_update, parsed, "acme")

        client.set_instructions.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.ci_fast
class TestMemoriesDispatch:
    @pytest.mark.asyncio
    async def test_memories_list_calls_runtime_client(
        self, gateway_with_mock_client, mock_update
    ):
        g, client = gateway_with_mock_client
        parsed = parse_message("/memories list")

        await g._handle_memories_command(mock_update, parsed, "acme")

        client.list_memories.assert_awaited_once_with(tenant_id="acme", agent_name=None)

    @pytest.mark.asyncio
    async def test_memories_list_with_agent_filter(
        self, gateway_with_mock_client, mock_update
    ):
        g, client = gateway_with_mock_client
        parsed = parse_message("/memories list agent=search_agent")

        await g._handle_memories_command(mock_update, parsed, "acme")

        client.list_memories.assert_awaited_once_with(
            tenant_id="acme", agent_name="search_agent"
        )

    @pytest.mark.asyncio
    async def test_memories_clear_strategies_calls_runtime_client(
        self, gateway_with_mock_client, mock_update
    ):
        g, client = gateway_with_mock_client
        parsed = parse_message("/memories clear strategies")

        await g._handle_memories_command(mock_update, parsed, "acme")

        client.clear_memories.assert_awaited_once_with(
            tenant_id="acme", category="strategies"
        )


@pytest.mark.unit
@pytest.mark.ci_fast
class TestJobsDispatch:
    @pytest.mark.asyncio
    async def test_jobs_list_calls_runtime_client(
        self, gateway_with_mock_client, mock_update
    ):
        g, client = gateway_with_mock_client
        parsed = parse_message("/jobs list")

        await g._handle_jobs_command(mock_update, parsed, "acme")

        client.list_jobs.assert_awaited_once_with(tenant_id="acme")

    @pytest.mark.asyncio
    async def test_jobs_create_parses_quoted_schedule(
        self, gateway_with_mock_client, mock_update
    ):
        g, client = gateway_with_mock_client
        parsed = parse_message('/jobs create "0 9 * * 1" weekly AI news')

        await g._handle_jobs_command(mock_update, parsed, "acme")

        client.create_job.assert_awaited_once()
        call = client.create_job.call_args
        assert call.kwargs["tenant_id"] == "acme"
        assert call.kwargs["schedule"] == "0 9 * * 1"
        assert call.kwargs["query"] == "weekly AI news"
        assert call.kwargs["name"] == "weekly AI news"

    @pytest.mark.asyncio
    async def test_jobs_create_without_quotes_shows_usage(
        self, gateway_with_mock_client, mock_update
    ):
        g, client = gateway_with_mock_client
        parsed = parse_message("/jobs create 0 9 * * 1 weekly")

        await g._handle_jobs_command(mock_update, parsed, "acme")

        client.create_job.assert_not_awaited()
        mock_update.message.reply_text.assert_awaited_once()
        assert "Usage" in mock_update.message.reply_text.call_args[0][0]

    @pytest.mark.asyncio
    async def test_jobs_delete_calls_runtime_client(
        self, gateway_with_mock_client, mock_update
    ):
        g, client = gateway_with_mock_client
        parsed = parse_message("/jobs delete abc12345")

        await g._handle_jobs_command(mock_update, parsed, "acme")

        client.delete_job.assert_awaited_once_with(tenant_id="acme", job_id="abc12345")


@pytest.mark.unit
@pytest.mark.ci_fast
class TestParseJobsCreateArgs:
    """Test the static helper for parsing /jobs create syntax."""

    def test_quoted_schedule_and_query(self):
        result = MessagingGateway._parse_jobs_create_args(
            '"0 9 * * 1" latest AI papers'
        )
        assert result == ("0 9 * * 1", "latest AI papers", "latest AI papers")

    def test_no_quotes_returns_none(self):
        assert MessagingGateway._parse_jobs_create_args("0 9 * * 1 latest") == (
            None,
            None,
            None,
        )

    def test_unclosed_quote_returns_none(self):
        assert MessagingGateway._parse_jobs_create_args('"0 9 * * 1 latest') == (
            None,
            None,
            None,
        )

    def test_empty_query_returns_none(self):
        assert MessagingGateway._parse_jobs_create_args('"0 9 * * 1"') == (
            None,
            None,
            None,
        )


def _message_update(
    text=None, caption=None, photo=None, video=None, user_id=7, chat_id=99
):
    """Full fake Telegram Update for driving _handle_message itself."""
    update = MagicMock()
    update.effective_user.id = user_id
    update.effective_chat.id = chat_id
    msg = update.message
    msg.text = text
    msg.caption = caption
    msg.photo = photo or []
    msg.video = video
    msg.reply_text = AsyncMock()
    msg.chat.send_action = AsyncMock()
    return update


def _bot_context(payload=b"", declared_size=None, download_error=None):
    """Fake PTB context recording the Telegram file-download boundary.

    ``bot.get_file(file_id)`` returns a file stub whose ``file_size`` is what
    Telegram advertises and whose ``download_as_bytearray`` yields the bytes.
    """
    ctx = MagicMock()
    photo_file = MagicMock()
    photo_file.file_size = declared_size
    if download_error is not None:
        photo_file.download_as_bytearray = AsyncMock(side_effect=download_error)
    else:
        photo_file.download_as_bytearray = AsyncMock(return_value=bytearray(payload))
    ctx.bot.get_file = AsyncMock(return_value=photo_file)
    return ctx


@pytest.mark.unit
@pytest.mark.ci_fast
class TestHandleMessage:
    """Drive the central _handle_message handler itself — registration gate,
    parse_message routing, media extraction, dispatch_agent call, and the
    chunked-reply loop. Every non-command Telegram message and the
    /search|/summarize|/report|/research|/code commands flow through here;
    previously only the sub-handlers were tested."""

    def _gateway(self, tenant_id="acme:acme"):
        g = MessagingGateway(bot_token="fake-token", runtime_url="http://runtime")
        g.runtime_client = MagicMock()
        g.runtime_client.dispatch_agent = AsyncMock(
            return_value={"message": "the answer"}
        )
        g.runtime_client.resolve_tenant = AsyncMock(
            return_value={"status": "ok", "tenant_id": tenant_id}
        )
        return g

    @pytest.mark.asyncio
    async def test_unregistered_user_is_gated_and_never_dispatched(self):
        from cogniverse_messaging.telegram_handler import format_registration_required

        g = self._gateway(tenant_id=None)
        update = _message_update(text="find sunsets")

        await g._handle_message(update, context=None)

        update.message.reply_text.assert_awaited_once_with(
            format_registration_required()
        )
        g.runtime_client.dispatch_agent.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_plain_text_dispatches_with_context_id_only(self):
        """The gateway passes only context_id — the runtime loads and stores
        this chat's history around the agent call, so the gateway sends no
        conversation_history and holds no memory connection."""
        g = self._gateway()
        update = _message_update(text="find sunsets over water")

        await g._handle_message(update, context=None)

        g.runtime_client.dispatch_agent.assert_awaited_once_with(
            agent_name="gateway_agent",
            query="find sunsets over water",
            tenant_id="acme:acme",
            context_id="99",
            context={},
            route=None,
            answer=None,
        )
        update.message.chat.send_action.assert_awaited_once_with("typing")
        update.message.reply_text.assert_awaited_once_with("the answer")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "command, route, answer",
        [
            ("/search", {"form": "raw_results"}, "never"),
            ("/summarize", {"form": "summary"}, None),
            ("/report", {"form": "detailed_report"}, None),
        ],
    )
    async def test_a_form_command_is_the_gateways_with_its_form_fixed(
        self, command, route, answer
    ):
        g = self._gateway()
        update = _message_update(text=f"{command} red kite on a beach")

        await g._handle_message(update, context=None)

        assert g.runtime_client.dispatch_agent.await_args_list == [
            call(
                agent_name="gateway_agent",
                query="red kite on a beach",
                tenant_id="acme:acme",
                context_id="99",
                context={},
                route=route,
                answer=answer,
            )
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "command, agent",
        [("/research", "deep_research_agent"), ("/code", "coding_agent")],
    )
    async def test_a_command_that_asks_for_an_agent_names_it(self, command, agent):
        g = self._gateway()
        update = _message_update(text=f"{command} red kite on a beach")

        await g._handle_message(update, context=None)

        assert g.runtime_client.dispatch_agent.await_args_list == [
            call(
                agent_name=agent,
                query="red kite on a beach",
                tenant_id="acme:acme",
                context_id="99",
                context={},
                route=None,
                answer=None,
            )
        ]

    @pytest.mark.asyncio
    async def test_help_replies_without_dispatching(self):
        from cogniverse_messaging.telegram_handler import format_help

        g = self._gateway()
        update = _message_update(text="/help")

        await g._handle_message(update, context=None)

        update.message.reply_text.assert_awaited_once_with(format_help())
        g.runtime_client.dispatch_agent.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_photo_with_caption_threads_media_context(self):
        """A photo is downloaded here (the bot token lives only in the gateway)
        and its bytes travel to the runtime base64-encoded, its source fixed
        as the tenant's images so the image itself is the query."""
        import base64

        g = self._gateway()
        photo = MagicMock()
        photo.file_id = "photo-file-123"
        update = _message_update(caption="what is in this image", photo=[photo])
        payload = b"\x89PNG\r\n\x1a\n" + b"pixel-bytes" * 4
        ctx = _bot_context(payload=payload, declared_size=len(payload))

        await g._handle_message(update, context=ctx)

        ctx.bot.get_file.assert_awaited_once_with("photo-file-123")
        kwargs = g.runtime_client.dispatch_agent.await_args.kwargs
        assert (kwargs["agent_name"], kwargs["route"], kwargs["answer"]) == (
            "gateway_agent",
            {"source": "image", "form": "raw_results"},
            "never",
        )
        assert kwargs["query"] == "what is in this image"
        assert kwargs["context"]["media_type"] == "photo"
        assert kwargs["context"]["media_file_id"] == "photo-file-123"
        assert kwargs["context"]["media_mime"] == "image/jpeg"
        assert base64.b64decode(kwargs["context"]["media_content_b64"]) == payload

    @pytest.mark.asyncio
    async def test_photo_without_caption_still_searches_by_image(self):
        import base64

        g = self._gateway()
        photo = MagicMock()
        photo.file_id = "photo-file-999"
        update = _message_update(photo=[photo])
        payload = b"\x89PNG\r\n\x1a\nno-caption"
        ctx = _bot_context(payload=payload, declared_size=len(payload))

        await g._handle_message(update, context=ctx)

        kwargs = g.runtime_client.dispatch_agent.await_args.kwargs
        assert (
            kwargs["agent_name"],
            kwargs["query"],
            kwargs["route"],
            kwargs["answer"],
        ) == (
            "gateway_agent",
            "Find visually similar images",
            {"source": "image", "form": "raw_results"},
            "never",
        )
        assert base64.b64decode(kwargs["context"]["media_content_b64"]) == payload

    @pytest.mark.asyncio
    async def test_oversized_photo_is_refused_before_download(self):
        from cogniverse_messaging.gateway import MAX_PHOTO_BYTES

        g = self._gateway()
        photo = MagicMock()
        photo.file_id = "photo-huge"
        update = _message_update(photo=[photo])
        ctx = _bot_context(payload=b"x", declared_size=MAX_PHOTO_BYTES + 1)

        await g._handle_message(update, context=ctx)

        # Refused on the advertised size — the bytes are never pulled, and
        # nothing is dispatched.
        ctx.bot.get_file.return_value.download_as_bytearray.assert_not_awaited()
        g.runtime_client.dispatch_agent.assert_not_awaited()
        reply = update.message.reply_text.await_args.args[0]
        assert "too large" in reply
        assert "5 MB" in reply

    @pytest.mark.asyncio
    async def test_photo_exceeding_cap_on_download_is_refused(self):
        from cogniverse_messaging.gateway import MAX_PHOTO_BYTES

        g = self._gateway()
        photo = MagicMock()
        photo.file_id = "photo-lying-size"
        update = _message_update(photo=[photo])
        # Telegram advertised a small size but delivered more than the cap.
        ctx = _bot_context(payload=b"x" * (MAX_PHOTO_BYTES + 1), declared_size=10)

        await g._handle_message(update, context=ctx)

        g.runtime_client.dispatch_agent.assert_not_awaited()
        assert "too large" in update.message.reply_text.await_args.args[0]

    @pytest.mark.asyncio
    async def test_photo_download_failure_replies_without_dispatching(self):
        g = self._gateway()
        photo = MagicMock()
        photo.file_id = "photo-broken"
        update = _message_update(photo=[photo])
        ctx = _bot_context(download_error=OSError("connection reset"))

        await g._handle_message(update, context=ctx)

        g.runtime_client.dispatch_agent.assert_not_awaited()
        assert "Could not download" in update.message.reply_text.await_args.args[0]

    @pytest.mark.asyncio
    async def test_video_with_caption_threads_media_context(self):
        g = self._gateway()
        video = MagicMock()
        video.file_id = "video-file-456"
        update = _message_update(caption="what happens in this clip", video=video)

        await g._handle_message(update, context=None)

        kwargs = g.runtime_client.dispatch_agent.await_args.kwargs
        assert kwargs["context"] == {
            "media_type": "video",
            "media_file_id": "video-file-456",
        }
        assert kwargs["query"] == "what happens in this clip"
        assert (kwargs["agent_name"], kwargs["route"], kwargs["answer"]) == (
            "gateway_agent",
            {"source": "video", "form": "raw_results"},
            "never",
        )

    @pytest.mark.asyncio
    async def test_empty_query_prompts_for_usage(self):
        g = self._gateway()
        update = _message_update(text="/search")

        await g._handle_message(update, context=None)

        g.runtime_client.dispatch_agent.assert_not_awaited()
        reply = update.message.reply_text.await_args.args[0]
        assert "query" in reply.lower() or "help" in reply.lower()

    @pytest.mark.asyncio
    async def test_wiki_command_delegates_to_wiki_handler_with_tenant(self):
        g = self._gateway()
        g._handle_wiki_command = AsyncMock()
        update = _message_update(text="/wiki search ColPali")

        await g._handle_message(update, context=None)

        args = g._handle_wiki_command.await_args.args
        assert args[0] is update
        assert args[1].is_wiki and args[1].wiki_subcommand == "search"
        assert args[2] == "acme:acme"
        g.runtime_client.dispatch_agent.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_long_response_is_replied_chunk_by_chunk(self):
        """A response beyond Telegram's message limit is split by
        format_agent_response and EVERY chunk is sent, in order."""
        from cogniverse_messaging.telegram_handler import format_agent_response

        long_message = "\n".join(f"line {i}: " + "x" * 80 for i in range(120))
        response = {"message": long_message}
        expected_chunks = format_agent_response(response)
        assert len(expected_chunks) >= 2  # exceeds MAX_MESSAGE_LENGTH -> split

        g = self._gateway()
        g.runtime_client.dispatch_agent = AsyncMock(return_value=response)
        update = _message_update(text="find clips")

        await g._handle_message(update, context=None)

        sent = [c.args[0] for c in update.message.reply_text.await_args_list]
        assert sent == expected_chunks


@pytest.mark.unit
@pytest.mark.ci_fast
class TestHandleHelp:
    @pytest.mark.asyncio
    async def test_help_command_replies_with_help_text(self):
        from cogniverse_messaging.gateway import MessagingGateway
        from cogniverse_messaging.telegram_handler import format_help

        g = MessagingGateway(bot_token="fake", runtime_url="http://runtime")
        update = _message_update(text="/help")

        await g._handle_help(update, context=None)

        update.message.reply_text.assert_awaited_once_with(format_help())


@pytest.mark.unit
@pytest.mark.ci_fast
class TestBuildAppCommandRegistration:
    """The live dispatch layer: every slash-command family must have its own
    CommandHandler on the real Application. The plain-text MessageHandler
    filters with ``~filters.COMMAND``, so a command without a CommandHandler
    matches no handler at all and Telegram silently drops it — /wiki,
    /instructions, /memories and /jobs were dead in every deployed chat."""

    def _build_app(self):
        g = MessagingGateway(bot_token="123:FAKE", runtime_url="http://x")
        return g, g.build_app()

    def test_every_command_family_has_a_command_handler(self):
        from telegram.ext import CommandHandler

        _, app = self._build_app()
        registered: set = set()
        for group in app.handlers.values():
            for handler in group:
                if isinstance(handler, CommandHandler):
                    registered |= set(handler.commands)
        assert {
            "start",
            "help",
            "search",
            "summarize",
            "report",
            "research",
            "code",
            "wiki",
            "instructions",
            "memories",
            "jobs",
        } <= registered

    def test_command_updates_are_excluded_from_message_handlers(self):
        """Executed with the real PTB filters: a bot_command update is
        rejected by every MessageHandler, so only a CommandHandler can
        route it — that is why the registration set above must be complete."""
        from datetime import datetime, timezone

        from telegram import Chat, Message, MessageEntity, Update, User
        from telegram.ext import MessageHandler

        message = Message(
            message_id=1,
            date=datetime.now(timezone.utc),
            chat=Chat(id=100, type="private"),
            from_user=User(id=42, first_name="u", is_bot=False),
            text="/wiki search foo",
            entities=[
                MessageEntity(type=MessageEntity.BOT_COMMAND, offset=0, length=5)
            ],
        )
        update = Update(update_id=1, message=message)

        _, app = self._build_app()
        message_handlers = [
            h
            for group in app.handlers.values()
            for h in group
            if isinstance(h, MessageHandler)
        ]
        assert message_handlers
        assert not any(h.filters.check_update(update) for h in message_handlers)

    def test_concurrent_updates_enabled(self):
        _, app = self._build_app()
        assert app.concurrent_updates == 32


@pytest.mark.unit
@pytest.mark.ci_fast
class TestErrorHandler:
    def test_error_handler_registered(self):
        g = MessagingGateway(bot_token="123:FAKE", runtime_url="http://x")
        app = g.build_app()
        assert g._handle_error in app.error_handlers

    @pytest.mark.asyncio
    async def test_error_handler_replies_to_the_user(self):
        from types import SimpleNamespace

        g = MessagingGateway(bot_token="123:FAKE", runtime_url="http://x")
        reply = AsyncMock()
        update = SimpleNamespace(effective_message=SimpleNamespace(reply_text=reply))
        await g._handle_error(update, SimpleNamespace(error=RuntimeError("boom")))

        reply.assert_awaited_once()
        assert "went wrong" in reply.await_args.args[0]

    @pytest.mark.asyncio
    async def test_error_handler_survives_missing_message(self):
        from types import SimpleNamespace

        g = MessagingGateway(bot_token="123:FAKE", runtime_url="http://x")
        await g._handle_error(None, SimpleNamespace(error=RuntimeError("boom")))

    @pytest.mark.asyncio
    async def test_error_handler_survives_failing_reply(self):
        from types import SimpleNamespace

        g = MessagingGateway(bot_token="123:FAKE", runtime_url="http://x")
        reply = AsyncMock(side_effect=RuntimeError("telegram down"))
        update = SimpleNamespace(effective_message=SimpleNamespace(reply_text=reply))
        await g._handle_error(update, SimpleNamespace(error=ValueError("x")))


@pytest.mark.unit
@pytest.mark.ci_fast
class TestTenantLookupOutage:
    @pytest.mark.asyncio
    async def test_message_during_resolve_outage_says_unavailable(self):
        """A runtime/Mem0 outage during tenant resolution must read as
        "temporarily unavailable", never as "please register" — every
        registered user looked unregistered for the outage's duration."""
        g = MessagingGateway(bot_token="123:FAKE", runtime_url="http://x")
        g.runtime_client = MagicMock()
        g.runtime_client.resolve_tenant = AsyncMock(
            return_value={"status": "unavailable", "message": "mem0 down"}
        )
        update = _message_update(text="hello there")
        await g._handle_message(update, context=None)

        sent = [c.args[0] for c in update.message.reply_text.await_args_list]
        assert any("temporarily unavailable" in s for s in sent), sent
        assert not any("register" in s.lower() for s in sent), sent


@pytest.mark.unit
@pytest.mark.ci_fast
class TestDispatchDegradesGracefully:
    @pytest.mark.asyncio
    async def test_cached_user_message_to_dead_runtime_replies_unavailable(self):
        """A cache-resolved (registered) user whose message hits a dead runtime
        gets the graceful 'temporarily unavailable' reply — dispatch degrades to
        a status dict rather than raising into the error handler as a crash."""
        import time as _time

        from cogniverse_messaging.runtime_client import RuntimeClient

        g = MessagingGateway(bot_token="123:FAKE", runtime_url="http://127.0.0.1:29071")
        g.runtime_client = RuntimeClient("http://127.0.0.1:29071", dispatch_timeout=1.0)
        # Pre-cache the tenant so resolution succeeds via the cache (no HTTP) and
        # the message reaches dispatch, which then degrades on the dead port.
        g._tenant_cache["7"] = ("acme:alice", _time.monotonic() + 60)

        update = _message_update(text="what is colpali")
        try:
            await g._handle_message(update, context=None)
        finally:
            await g.runtime_client.close()

        sent = [c.args[0] for c in update.message.reply_text.await_args_list]
        assert any("temporarily unavailable" in s for s in sent), sent


@pytest.mark.unit
@pytest.mark.ci_fast
class TestRuntimeReachabilityProbe:
    @pytest.mark.asyncio
    async def test_probe_false_when_runtime_dead(self):
        from cogniverse_messaging.runtime_client import RuntimeClient

        g = MessagingGateway(bot_token="123:FAKE", runtime_url="http://127.0.0.1:29071")
        g.runtime_client = RuntimeClient("http://127.0.0.1:29071")
        try:
            assert await g._log_runtime_reachability() is False
        finally:
            await g.runtime_client.close()

    @pytest.mark.asyncio
    async def test_probe_true_when_runtime_healthy(self):
        import httpx
        from cogniverse_messaging.runtime_client import RuntimeClient

        g = MessagingGateway(bot_token="123:FAKE", runtime_url="http://runtime")
        g.runtime_client = RuntimeClient("http://runtime")
        g.runtime_client._client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda r: httpx.Response(200)),
            base_url="http://runtime",
        )
        try:
            assert await g._log_runtime_reachability() is True
        finally:
            await g.runtime_client.close()
