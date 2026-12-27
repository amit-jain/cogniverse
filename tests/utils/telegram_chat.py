"""A Telegram chat for tests: a local Bot API server, the real
python-telegram-bot client pointed at it, and the messaging gateway talking to
a runtime app in this process.

Telegram's own servers need a bot token tests do not hold, so the server is
local (PTB's ``base_url`` / ``base_file_url``); every line of PTB client code
that runs in production runs against it.
"""

from __future__ import annotations

import contextlib
import json
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Tuple
from urllib.parse import parse_qs

import httpx
from fastapi import FastAPI
from telegram import Bot, Chat, Message, PhotoSize, Update, Video

TOKEN = "123456:TESTTOKEN"


class BotApi:
    """The Bot API methods the gateway calls. ``files`` holds the bytes
    served for each file id, ``sent`` every message sent, in order, as
    ``(chat_id, text)``. ``declared_size`` overrides the size ``getFile``
    reports and ``serve_file_error`` fails each file fetch with that status."""

    def __init__(self) -> None:
        self.files: Dict[str, bytes] = {}
        self.sent: List[Tuple[int, str]] = []
        self.declared_size: Optional[int] = None
        self.serve_file_error: Optional[int] = None
        self._lock = threading.Lock()
        api = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _json(self, obj, status=200):
                body = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                fields = {
                    key: values[0]
                    for key, values in parse_qs(
                        self.rfile.read(length).decode() if length else ""
                    ).items()
                }
                status, answer = api._answer(self.path.rsplit("/", 1)[1], fields)
                self._json(answer, status)

            def do_GET(self):
                file_id = self.path.rsplit("/", 1)[1]
                body = api.files.get(file_id)
                status = api.serve_file_error or (200 if body is not None else 404)
                self.send_response(status)
                if status == 200:
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.end_headers()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def _answer(self, method: str, fields: Dict[str, str]) -> Tuple[int, dict]:
        if method == "getMe":
            return 200, {
                "ok": True,
                "result": {
                    "id": 123456,
                    "is_bot": True,
                    "first_name": "Test",
                    "username": "test_bot",
                },
            }
        if method == "getFile":
            file_id = fields["file_id"]
            size = (
                self.declared_size
                if self.declared_size is not None
                else len(self.files.get(file_id, b""))
            )
            return 200, {
                "ok": True,
                "result": {
                    "file_id": file_id,
                    "file_unique_id": f"unique-{file_id}",
                    "file_size": size,
                    "file_path": f"files/{file_id}",
                },
            }
        if method == "sendMessage":
            chat_id = int(fields["chat_id"])
            with self._lock:
                self.sent.append((chat_id, fields["text"]))
            return 200, {
                "ok": True,
                "result": {
                    "message_id": 2,
                    "date": 0,
                    "chat": {"id": chat_id, "type": "private"},
                    "text": fields["text"],
                },
            }
        if method == "sendChatAction":
            return 200, {"ok": True, "result": True}
        return 404, {"ok": False, "description": "unknown method"}

    def texts(self, chat_id: int) -> List[str]:
        """Every message sent to ``chat_id``, oldest first."""
        with self._lock:
            return [text for chat, text in self.sent if chat == chat_id]

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


@contextlib.contextmanager
def bot_api():
    """A live local Bot API server."""
    api = BotApi()
    try:
        yield api
    finally:
        api.close()


@contextlib.asynccontextmanager
async def telegram_bot(api: BotApi):
    """The real PTB ``Bot`` talking to ``api``."""
    bot = Bot(
        token=TOKEN,
        base_url=f"http://127.0.0.1:{api.port}/bot",
        base_file_url=f"http://127.0.0.1:{api.port}/file/bot",
    )
    await bot.initialize()
    try:
        yield bot
    finally:
        await bot.shutdown()


def _update(bot: Bot, chat_id: int, user_id: int, **message_fields: Any) -> Update:
    chat = Chat(id=chat_id, type=Chat.PRIVATE)
    message = Message(
        message_id=1, date=datetime.now(timezone.utc), chat=chat, **message_fields
    )
    message.set_bot(bot)
    chat.set_bot(bot)
    update = Update(update_id=1, message=message)
    update.set_bot(bot)
    # effective_user is derived from from_user, which Message treats as
    # immutable; the gateway only reads its id.
    object.__setattr__(update, "_effective_user", SimpleNamespace(id=user_id))
    return update


def text_update(bot: Bot, text: str, chat_id: int = 99, user_id: int = 7) -> Update:
    """A real PTB Update carrying a text message."""
    return _update(bot, chat_id, user_id, text=text)


def photo_update(
    bot: Bot,
    file_id: str,
    file_size: int,
    caption: Optional[str] = None,
    chat_id: int = 99,
    user_id: int = 7,
) -> Update:
    """A real PTB Update carrying a real PhotoSize."""
    photo = PhotoSize(
        file_id=file_id,
        file_unique_id=f"unique-{file_id}",
        width=96,
        height=96,
        file_size=file_size,
    )
    return _update(bot, chat_id, user_id, caption=caption, photo=(photo,))


def video_update(
    bot: Bot,
    file_id: str,
    caption: Optional[str] = None,
    chat_id: int = 99,
    user_id: int = 7,
) -> Update:
    """A real PTB Update carrying a real Video."""
    video = Video(
        file_id=file_id,
        file_unique_id=f"unique-{file_id}",
        width=96,
        height=96,
        duration=3,
    )
    return _update(bot, chat_id, user_id, caption=caption, video=video)


class TelegramRuntime:
    """The messaging gateway of one bot, its runtime client calling the
    runtime's agent routes in this process on ``dispatcher``. ``replies``
    keeps each reply the runtime gave an agent request: ``(status, body)``."""

    def __init__(self, gateway, bot: Bot, api: BotApi, replies: list) -> None:
        self.gateway = gateway
        self.bot = bot
        self.api = api
        self.replies = replies

    async def receive(self, update: Update) -> None:
        """Hand ``update`` to the gateway as the PTB application does."""
        await self.gateway._handle_message(update, SimpleNamespace(bot=self.bot))


@contextlib.asynccontextmanager
async def telegram_runtime(api: BotApi, dispatcher, users: Mapping[int, str]):
    """A ``TelegramRuntime`` over ``dispatcher``. ``users`` names the tenant
    of each registered Telegram user, as ``/admin/messaging/resolve``
    answers it."""
    from cogniverse_messaging.gateway import MessagingGateway

    from cogniverse_runtime.routers import agents as agents_router

    app = FastAPI()
    app.include_router(agents_router.router, prefix="/agents")

    @app.get("/admin/messaging/resolve")
    async def resolve(platform: str, external_user_id: str) -> dict:
        return {"tenant_id": users.get(int(external_user_id))}

    replies: list = []

    async def keep(response: httpx.Response) -> None:
        if response.request.url.path.startswith("/agents/"):
            await response.aread()
            replies.append((response.status_code, response.json()))

    gateway = MessagingGateway(bot_token=TOKEN, runtime_url="http://runtime")
    held = agents_router._dispatcher
    agents_router._dispatcher = dispatcher
    try:
        async with (
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://runtime",
                event_hooks={"response": [keep]},
            ) as client,
            telegram_bot(api) as bot,
        ):
            gateway.runtime_client._client = client
            yield TelegramRuntime(gateway, bot, api, replies)
    finally:
        agents_router._dispatcher = held
