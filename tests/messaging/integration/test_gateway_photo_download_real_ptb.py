"""The gateway's photo download, driven through real python-telegram-bot.

The gateway is the only component holding the bot token, so a photo's bytes must
be fetched here and carried to the runtime. This exercises that with a REAL
``telegram.Bot`` — real request building, real ``getFile`` round trip, real
``File.download_as_bytearray`` — pointed at a local server implementing the Bot
API endpoints the gateway uses (``base_url`` / ``base_file_url`` are supported
by PTB precisely for this).

Telegram's own servers need a bot token this environment does not have, so the
SERVER is local; every line of PTB client code that runs in production runs
here. A wrong method name, a missing await, a mishandled ``file_path``, or
bytes that never make it into the dispatch context all fail this test — none of
which a mocked bot object would catch.

The assertion is the outcome: the base64 payload the runtime receives decodes
byte-for-byte to the image the server served.
"""

from __future__ import annotations

import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
from cogniverse_messaging.gateway import MAX_PHOTO_BYTES, MessagingGateway
from PIL import Image

from tests.utils.telegram_chat import TOKEN, bot_api, photo_update, telegram_bot

pytestmark = [pytest.mark.integration]

FILE_ID = "AgACfile"


def _png(colour: tuple[int, int, int], size: int = 96) -> bytes:
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    arr[:, :] = colour
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def served():
    """A live local Bot API server; tests set what it serves."""
    with bot_api() as api:
        yield api


@pytest.fixture
async def real_bot(served):
    async with telegram_bot(served) as bot:
        yield bot


def _gateway(dispatched: dict, tenant_id="acme:acme"):
    g = MessagingGateway(bot_token=TOKEN, runtime_url="http://runtime")

    async def _dispatch(**kwargs):
        dispatched.update(kwargs)
        return {"message": "the answer"}

    async def _resolve(_platform, _user_id):
        return {"status": "ok", "tenant_id": tenant_id}

    g.runtime_client = SimpleNamespace(
        dispatch_agent=_dispatch, resolve_tenant=_resolve
    )
    return g


@pytest.mark.asyncio
async def test_photo_bytes_reach_the_runtime_unchanged(real_bot, served):
    """The real PTB download path lands the exact served bytes in the context."""
    payload = _png((10, 120, 200))
    served.files[FILE_ID] = payload

    dispatched: dict = {}
    gateway = _gateway(dispatched)
    update = photo_update(real_bot, FILE_ID, len(payload), caption="what is this")

    await gateway._handle_message(update, SimpleNamespace(bot=real_bot))

    assert (dispatched["agent_name"], dispatched["route"], dispatched["answer"]) == (
        "gateway_agent",
        {"source": "image", "form": "raw_results"},
        "never",
    )
    assert dispatched["query"] == "what is this"
    assert served.texts(99) == ["the answer"]
    ctx = dispatched["context"]
    assert ctx["media_type"] == "photo"
    assert ctx["media_file_id"] == FILE_ID
    assert ctx["media_mime"] == "image/jpeg"
    # Byte-for-byte: what the server served is what the runtime receives.
    assert base64.b64decode(ctx["media_content_b64"]) == payload
    # And it is a real decodable image, not a truncated transfer.
    assert Image.open(io.BytesIO(base64.b64decode(ctx["media_content_b64"]))).size == (
        96,
        96,
    )


@pytest.mark.asyncio
async def test_oversized_photo_is_refused_and_never_dispatched(real_bot, served):
    served.files[FILE_ID] = _png((5, 5, 5))
    served.declared_size = MAX_PHOTO_BYTES + 1

    dispatched: dict = {}
    gateway = _gateway(dispatched)
    update = photo_update(real_bot, FILE_ID, MAX_PHOTO_BYTES + 1)

    await gateway._handle_message(update, SimpleNamespace(bot=real_bot))

    assert dispatched == {}
    assert served.texts(99) == [
        "That image is too large (5 MB). Please send one under 5 MB."
    ]


@pytest.mark.asyncio
async def test_download_failure_does_not_dispatch(real_bot, served):
    """A real HTTP failure on the file fetch must not send a half-formed query."""
    served.files[FILE_ID] = _png((9, 9, 9))
    served.serve_file_error = 500

    dispatched: dict = {}
    gateway = _gateway(dispatched)
    update = photo_update(real_bot, FILE_ID, 1234)

    await gateway._handle_message(update, SimpleNamespace(bot=real_bot))

    assert dispatched == {}
    assert served.texts(99) == [
        "Could not download that photo — please try sending it again."
    ]
