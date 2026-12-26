"""The /v1 token stream driven end to end by a real LM.

The production app, the real dispatcher and the served summarizer stream a
real LM's answer through ``dispatch_stream``, the agent's token events and the
SSE framing. The summarizer resolves its LM from the configured endpoint, and
that endpoint is a recording HTTP proxy in front of the provisioned model, so
each assertion names the request that reached the LM. Fault cases point the
same endpoint at a dead port or at an HTTP server that answers 413.

Grounding is real: every tenant configures a text profile served by the PyLate
encoder sidecar over a Vespa this module owns. The answering tenants' schema is
deployed and empty, so their grounding search runs and retrieves nothing. One
tenant never deployed its schema and has nothing to search: /v1 and A2A answer
it with the canned reply, streamed or not, without an LM request. Another
tenant's encoder is a dead port: its search fails and the turn fails with it.

Comparability: the streamed turn runs first under a per-run marker, so the
DSPy request cache cannot answer it and the model's tokens stream. The same
request served non-streamed is then answered from that cache with the same
completion, and the proxy proves it: one upstream request across both turns.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import gc
import json
import logging
import os
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pytest
import uvicorn

from cogniverse_agents.summarizer_agent import SummarizerAgent, SummarizerDeps
from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_core.memory.manager import affirm_memory_profile
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.inference_auth import (
    endpoint_root,
    inference_headers,
)
from cogniverse_foundation.config.llm_factory import create_dspy_lm
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.token_budget import (
    ContextWindowEndpointUnreachableError,
)
from cogniverse_foundation.config.unified_config import (
    BackendProfileConfig,
    SystemConfig,
)
from cogniverse_foundation.config.utils import get_config
from cogniverse_runtime import main as runtime_main
from cogniverse_runtime.agent_dispatcher import (
    GROUNDING_NO_DEPLOYED_SCHEMA_FOR_PROFILE,
    AgentDispatcher,
    AnswerGroundingUnavailable,
)
from cogniverse_runtime.routers import openai_compat
from cogniverse_vespa.config.config_store import VespaConfigStore
from tests.utils.a2a_protocol import a2a_app
from tests.utils.hermetic_llm import MODEL
from tests.utils.vespa_docker import VespaDockerManager
from tests.utils.vespa_test_helpers import TEXT_PROFILE

pytestmark = [pytest.mark.integration, pytest.mark.no_shared_vespa]

REPO_ROOT = Path(__file__).resolve().parents[3]
SCHEMAS_DIR = REPO_ROOT / "configs" / "schemas"
SHIPPED_CONFIG = json.loads((REPO_ROOT / "configs" / "config.json").read_text())
# The profile every tenant here grounds on: the shipped text profile, served by
# the text embedder, so a grounding search really runs against Vespa.
GROUNDING_PROFILE = TEXT_PROFILE
GROUNDING_PROFILE_DATA = SHIPPED_CONFIG["backend"]["profiles"][GROUNDING_PROFILE]
GROUNDING_SCHEMA = GROUNDING_PROFILE_DATA["schema_name"]
GROUNDING_EMBEDDING_SERVICE = GROUNDING_PROFILE_DATA["inference_services"]["embedding"]
AGENT = "summarizer_agent"
AGENT_CLASS = SummarizerAgent.__name__
MODEL_NAME = next(
    name
    for name, agent in SHIPPED_CONFIG["harness"]["models"].items()
    if agent == AGENT
)
SUMMARY_CAP = SummarizerDeps.model_fields["max_summary_length"].default
REPORT_AGENT = "detailed_report_agent"
TENANT_A = "sselive:alpha"
TENANT_B = "sselive:beta"
# Configures the profile but never deployed its schema: nothing to search.
TENANT_NOTHING = "sselive:nothing"
# Deployed its schema, but its embedding service is a dead port: the grounding
# search runs and fails.
TENANT_FAILING = "sselive:failing"
KEY_A = "sse-live-key-alpha"
KEY_B = "sse-live-key-beta"
KEY_NOTHING = "sse-live-key-nothing"
KEY_FAILING = "sse-live-key-failing"
UNREACHABLE_EMBEDDING_SERVICE = f"{GROUNDING_EMBEDDING_SERVICE}_unreachable"
NOTHING_TO_SEARCH_REPLY = (
    f"Tenant {TENANT_NOTHING} has no deployed search schema for its profiles "
    f"({GROUNDING_PROFILE}), so there is nothing to search for this request."
)
GROUNDING_FAILURE_TYPE = AnswerGroundingUnavailable.__name__
GROUNDING_FAILURE_MESSAGE = (
    f"{AGENT} failed with {GROUNDING_FAILURE_TYPE}. See server logs for detail."
)
# The grounding search does not rewrite the query (the tenant's switch is
# off) and the answer's streamed request never runs: the LM is not called.
GROUNDING_FAILURE_LM_STREAM_FLAGS = []
RUN = uuid.uuid4().hex[:12]

# Budgets are measured (see the commit body): refusal plus one retry backoff
# ends well inside it, a hang-up lands inside one disconnect poll.
DEAD_PORT_BUDGET_SECONDS = 10.0
DISCONNECT_BUDGET_SECONDS = 5.0
# Measured with the same 5 ms ticker as the admin routes
# (tests/runtime/integration/test_admin_harness_keys.py:216-246), less the time
# a garbage collection (which stops every thread) spent inside each gap. Eight
# live streams keep the LM threads busy, and at the largest gaps a stack
# sampler finds the loop idle in select, waiting for the GIL: 31-110 ms over
# ten runs. The structural pins below separate a blocked loop from a busy
# process; this bound catches a blocking call on the loop.
LOOP_GAP_BUDGET_SECONDS = 0.15
# DSPy drives a streamed LM call as this coroutine on the loop that called
# streamify (anyio's from-thread bridge).
LM_STREAM_TASK_QUALNAME = "AsyncIOBackend.run_async_from_thread.<locals>.task_wrapper"
LM_413_ERROR_TYPE = "APIError"
# The summarizer reads its endpoint's context window before the first
# completion; a dead port fails that read.
LM_UNREACHABLE_ERROR_TYPE = ContextWindowEndpointUnreachableError.__name__
# The grounding search over the tenant's empty schema retrieves nothing, so the
# summarizer sends the question as both its content and its query.
MARKER_COPIES_PER_REQUEST = 2

# Forces a long answer (past the summary cap), a paragraph break and a quoted
# phrase: whitespace, JSON escapes and truncation are all on the streamed path.
HARD_PROMPT = (
    "[{marker}] In three paragraphs of at least sixty words each, separated by "
    'blank lines, explain why ice floats on water. Quote the phrase "less '
    'dense" exactly once.'
)

CHUNK_KEYS = {"id", "object", "created", "model", "choices"}
CHOICE_KEYS = {"index", "delta", "finish_reason"}
USAGE_KEYS = {"prompt_tokens", "completion_tokens", "total_tokens"}


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class RecordingProxy:
    """A real HTTP hop in front of the LM that records every completion request
    body. It also relays the model listing and ``/tokenize`` a budgeted LM
    reads before completing, with the upstream's credentials, as the router in
    front of the served model does; those are not recorded."""

    def __init__(self, upstream: str) -> None:
        self.upstream = upstream.rstrip("/")
        upstream_root = endpoint_root(self.upstream)
        upstream_auth = dict(inference_headers(upstream_root))
        self.requests: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                return

            def _relay(self, method: str, raw: bytes | None) -> None:
                # Relayed bytes are the upstream's raw body, so ask for it
                # unencoded: the relayed headers carry no Content-Encoding.
                headers = {
                    "Content-Type": "application/json",
                    "Accept-Encoding": "identity",
                    **upstream_auth,
                }
                if self.headers.get("Authorization"):
                    headers["Authorization"] = self.headers["Authorization"]
                target = (
                    f"{proxy.upstream}{self.path[len('/v1') :]}"
                    if self.path.startswith("/v1")
                    else f"{upstream_root}{self.path}"
                )
                with httpx.stream(
                    method, target, content=raw, headers=headers, timeout=180.0
                ) as upstream:
                    self.send_response(upstream.status_code)
                    self.send_header(
                        "Content-Type",
                        upstream.headers.get("content-type", "application/json"),
                    )
                    self.end_headers()
                    try:
                        for piece in upstream.iter_raw():
                            self.wfile.write(piece)
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        return

            def do_GET(self) -> None:
                self._relay("GET", None)

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if self.path.endswith("/chat/completions"):
                    with proxy._lock:
                        proxy.requests.append(json.loads(raw))
                self._relay("POST", raw)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.api_base = f"http://127.0.0.1:{self._server.server_address[1]}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def recorded(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self.requests)

    def clear(self) -> None:
        with self._lock:
            self.requests.clear()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


class StatusServer:
    """A real HTTP LM endpoint that lists its model and counts tokens, as a
    served model does, and rejects every completion with one status."""

    def __init__(self, status: int, body: bytes) -> None:
        self.hits = 0
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                return

            def _json(self, payload: Dict[str, Any]) -> None:
                encoded = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def do_GET(self) -> None:
                self._json(
                    {
                        "object": "list",
                        "data": [{"id": MODEL, "max_model_len": 8192}],
                    }
                )

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if self.path == "/tokenize":
                    messages = json.loads(raw)["messages"]
                    words = sum(len(str(m["content"]).split()) for m in messages)
                    self._json({"count": words + 4 * len(messages), "tokens": []})
                    return
                server.hits += 1
                self.send_response(status)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.api_base = f"http://127.0.0.1:{self._server.server_address[1]}/v1"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def _config_with_primary(api_base: str, directory: Path) -> Path:
    """The activated session config with the primary LM moved to ``api_base``."""
    source = json.loads(Path(os.environ["COGNIVERSE_CONFIG"]).read_text())
    config = copy.deepcopy(source)
    config["llm_config"]["primary"]["api_base"] = api_base
    target = directory / f"config-{uuid.uuid4().hex[:8]}.json"
    target.write_text(json.dumps(config))
    return target


@pytest.fixture(scope="module")
def upstream_base(ensure_served_llms) -> str:
    return os.environ["TEST_LLM_API_BASE"]


@pytest.fixture(scope="module")
def proxy(upstream_base):
    hop = RecordingProxy(upstream_base)
    yield hop
    hop.close()


@pytest.fixture(scope="module")
def stream_vespa():
    """A Vespa this module owns: the config store and the tenants' schemas."""
    from cogniverse_vespa.metadata_schemas import (
        create_config_metadata_schema,
        create_organization_metadata_schema,
        create_tenant_metadata_schema,
    )
    from cogniverse_vespa.vespa_schema_manager import VespaSchemaManager
    from tests.conftest import _shared_vespa_application_package

    manager = VespaDockerManager()
    info = manager.start_container(f"live-lm-stream-{uuid.uuid4().hex}")
    try:
        manager.wait_for_config_ready(info)
        package = _shared_vespa_application_package(
            [
                create_config_metadata_schema(),
                create_organization_metadata_schema(),
                create_tenant_metadata_schema(),
            ]
        )
        VespaSchemaManager(
            backend_endpoint="http://localhost", backend_port=info["config_port"]
        )._deploy_package(lambda: package)
        manager.wait_for_application_ready(info)
        yield info
    finally:
        manager.stop_container(info)


def _tenant_backend(config_manager: ConfigManager, tenant_id: str):
    """The ingestion backend the worker builds for a tenant."""
    from cogniverse_runtime.ingestion.processors.embedding_generator.backend_factory import (  # noqa: E501
        BackendFactory,
    )

    return BackendFactory.create(
        "vespa",
        tenant_id,
        {},
        config_manager=config_manager,
        schema_loader=FilesystemSchemaLoader(SCHEMAS_DIR),
    )


@pytest.fixture(scope="module")
def dispatcher(stream_vespa, text_embedder_url):
    """Each tenant configures the document profile; the answering tenants'
    schema is deployed through the production path and holds no documents."""
    config_manager = ConfigManager(
        store=VespaConfigStore(
            backend_url="http://localhost", backend_port=stream_vespa["http_port"]
        )
    )
    config_manager.set_system_config(
        SystemConfig(
            backend_url="http://localhost",
            backend_port=stream_vespa["http_port"],
            inference_service_urls={
                GROUNDING_EMBEDDING_SERVICE: text_embedder_url,
                UNREACHABLE_EMBEDDING_SERVICE: f"http://127.0.0.1:{_free_port()}",
            },
        )
    )
    unreachable = copy.deepcopy(GROUNDING_PROFILE_DATA)
    unreachable["inference_services"]["embedding"] = UNREACHABLE_EMBEDDING_SERVICE
    for tenant_id, profile_data, deployed in (
        (TENANT_A, GROUNDING_PROFILE_DATA, True),
        (TENANT_B, GROUNDING_PROFILE_DATA, True),
        (TENANT_NOTHING, GROUNDING_PROFILE_DATA, False),
        (TENANT_FAILING, unreachable, True),
    ):
        config_manager.add_backend_profile(
            BackendProfileConfig.from_dict(GROUNDING_PROFILE, profile_data),
            tenant_id=tenant_id,
        )
        if deployed:
            _tenant_backend(config_manager, tenant_id).schema_registry.deploy_schemas(
                tenant_id, [GROUNDING_SCHEMA]
            )
    # As startup does: the text embedder is deployed, so agents open memories.
    affirm_memory_profile(config_manager)
    registry = AgentRegistry(tenant_id=TENANT_A, config_manager=config_manager)
    for name in (AGENT, REPORT_AGENT):
        shipped = SHIPPED_CONFIG["agents"][name]
        registry.register_agent(
            AgentEndpoint(
                name=name,
                url=shipped["url"],
                capabilities=shipped["capabilities"],
                modalities=shipped.get("modalities", []),
                streams_answer_tokens=shipped["streams_answer_tokens"],
            )
        )
    return AgentDispatcher(
        agent_registry=registry,
        config_manager=config_manager,
        schema_loader=FilesystemSchemaLoader(SCHEMAS_DIR),
    )


def _point_primary_at(api_base: str, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv(
        "COGNIVERSE_CONFIG", str(_config_with_primary(api_base, tmp_path))
    )


@pytest.fixture()
def app(dispatcher, tmp_path, continuation_store):
    """The production app with the /v1 wiring its lifespan performs."""
    config = get_config(tenant_id=TENANT_A, config_manager=dispatcher._config_manager)
    runtime_main.configure_ambient_dspy(create_dspy_lm(config.get_llm_config().primary))
    openai_compat.set_dispatcher_provider(lambda: dispatcher)
    openai_compat.set_api_keys(
        {
            KEY_A: TENANT_A,
            KEY_B: TENANT_B,
            KEY_NOTHING: TENANT_NOTHING,
            KEY_FAILING: TENANT_FAILING,
        }
    )
    openai_compat.set_model_map(dict(SHIPPED_CONFIG["harness"]["models"]))
    openai_compat.set_key_resolver(None)
    openai_compat.set_continuation_store(continuation_store)
    yield runtime_main.app
    openai_compat.set_dispatcher_provider(None)
    openai_compat.set_api_keys({})
    openai_compat.set_model_map({})
    openai_compat.set_continuation_store(None)


@pytest.fixture()
async def client(app):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver", timeout=300.0
    ) as http_client:
        yield http_client


def _auth(key: str) -> Dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def _body(prompt: str, stream: bool, **extra: Any) -> Dict[str, Any]:
    return {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "stream": stream,
        **extra,
    }


def _data_lines(raw: str) -> List[str]:
    return [
        line[len("data: ") :] for line in raw.splitlines() if line.startswith("data: ")
    ]


def _frames(raw: str) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in _data_lines(raw) if line != "[DONE]"]


def _deltas(raw: str) -> List[str]:
    return [
        frame["choices"][0]["delta"]["content"]
        for frame in _frames(raw)
        if frame.get("choices") and "content" in frame["choices"][0]["delta"]
    ]


def _user_messages(request: Dict[str, Any]) -> str:
    return "\n".join(
        str(message.get("content"))
        for message in request["messages"]
        if message.get("role") == "user"
    )


def _assert_framing(raw: str, *, usage_requested: bool) -> str:
    """Pin the SSE framing of one completed streamed turn; return its text."""
    lines = _data_lines(raw)
    assert lines.count("[DONE]") == 1
    assert lines[-1] == "[DONE]"
    frames = _frames(raw)
    assert [frame for frame in frames if "error" in frame] == []
    assert {frame["id"] for frame in frames} == {frames[0]["id"]}
    assert frames[0]["id"].startswith("chatcmpl-")
    assert {frame["object"] for frame in frames} == {"chat.completion.chunk"}
    assert {frame["model"] for frame in frames} == {MODEL_NAME}
    assert {frame["created"] for frame in frames} == {frames[0]["created"]}

    usage_frames = [frame for frame in frames if "usage" in frame]
    choice_frames = [frame for frame in frames if frame["choices"]]
    if usage_requested:
        assert usage_frames == [frames[-1]]
        assert set(frames[-1]) == CHUNK_KEYS | {"usage"}
        assert frames[-1]["choices"] == []
        usage = frames[-1]["usage"]
        assert set(usage) == USAGE_KEYS
        assert (
            usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
        )
        assert choice_frames == frames[:-1]
    else:
        assert usage_frames == []
        assert choice_frames == frames

    for frame in choice_frames:
        assert set(frame) == CHUNK_KEYS
        assert len(frame["choices"]) == 1
        assert set(frame["choices"][0]) == CHOICE_KEYS
        assert frame["choices"][0]["index"] == 0
    assert choice_frames[0]["choices"][0] == {
        "index": 0,
        "delta": {"role": "assistant"},
        "finish_reason": None,
    }
    assert choice_frames[-1]["choices"][0] == {
        "index": 0,
        "delta": {},
        "finish_reason": "stop",
    }
    middle = choice_frames[1:-1]
    for frame in middle:
        assert set(frame["choices"][0]["delta"]) == {"content"}
        assert frame["choices"][0]["finish_reason"] is None
    return "".join(frame["choices"][0]["delta"]["content"] for frame in middle)


def _a2a_app(dispatcher, redis_url: str):
    """The runtime's ``/a2a`` protocol over the production executor and store."""
    return a2a_app(dispatcher._registry, dispatcher, redis_url)


@contextlib.asynccontextmanager
async def _served(app, lifespan: str = "off"):
    """``app`` on a real uvicorn socket, served from this test's loop."""
    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(
            app, host="127.0.0.1", port=port, lifespan=lifespan, log_level="warning"
        )
    )
    serving = asyncio.create_task(server.serve())
    try:
        while not server.started:
            await asyncio.sleep(0.01)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await serving


def _point_every_lm_at(api_base: str, dispatcher, tmp_path: Path, monkeypatch):
    """The configured primary and the ambient DSPy LM both behind ``api_base``,
    so any LM call the turn makes is a request the proxy records."""
    _point_primary_at(api_base, tmp_path, monkeypatch)
    config = get_config(
        tenant_id=TENANT_NOTHING, config_manager=dispatcher._config_manager
    )
    runtime_main.configure_ambient_dspy(create_dspy_lm(config.get_llm_config().primary))


def _a2a_request(
    agent_name: str, tenant_id: str, query: str, stream: bool
) -> Dict[str, Any]:
    marker = uuid.uuid4().hex[:8]
    return {
        "jsonrpc": "2.0",
        "id": f"live-{marker}",
        "method": "message/stream" if stream else "message/send",
        "params": {
            "message": {
                "kind": "message",
                "role": "user",
                "message_id": f"m-{marker}",
                "parts": [{"kind": "text", "text": query}],
            },
            "metadata": {
                "agent_name": agent_name,
                "query": query,
                "tenant_id": tenant_id,
                "stream": stream,
            },
        },
    }


def _a2a_events(raw: str) -> List[Dict[str, Any]]:
    return [json.loads(line)["result"] for line in _data_lines(raw)]


def _status_text(event: Dict[str, Any]) -> Dict[str, Any]:
    return json.loads(event["status"]["message"]["parts"][0]["text"])


class TestNothingToSearch:
    """A tenant with nothing to search gets the canned reply on every transport,
    streamed or not, and no LM request is made for it."""

    async def test_v1_stream_and_plain_turn_return_the_canned_reply(
        self, app, dispatcher, proxy, tmp_path, monkeypatch
    ):
        _point_every_lm_at(proxy.api_base, dispatcher, tmp_path, monkeypatch)
        proxy.clear()
        prompt = HARD_PROMPT.format(marker=f"{RUN}-nothing-v1")

        async with _served(app) as url:
            async with httpx.AsyncClient(base_url=url, timeout=300.0) as http:
                streamed = await http.post(
                    "/v1/chat/completions",
                    json=_body(
                        prompt, stream=True, stream_options={"include_usage": True}
                    ),
                    headers=_auth(KEY_NOTHING),
                )
                plain = await http.post(
                    "/v1/chat/completions",
                    json=_body(prompt, stream=False),
                    headers=_auth(KEY_NOTHING),
                )

        assert streamed.status_code == 200
        assert streamed.headers["content-type"].startswith("text/event-stream")
        assert (
            _assert_framing(streamed.text, usage_requested=True)
            == NOTHING_TO_SEARCH_REPLY
        )
        assert _deltas(streamed.text) == [NOTHING_TO_SEARCH_REPLY]
        assert plain.status_code == 200
        assert plain.json()["choices"][0]["message"]["content"] == (
            NOTHING_TO_SEARCH_REPLY
        )
        assert proxy.recorded() == []

    @pytest.mark.parametrize(
        ("agent_name", "answer_field"),
        [(AGENT, "summary"), (REPORT_AGENT, "executive_summary")],
    )
    async def test_a2a_stream_and_send_return_the_canned_reply(
        self,
        dispatcher,
        proxy,
        tmp_path,
        monkeypatch,
        workflow_state_redis_url,
        agent_name,
        answer_field,
    ):
        _point_every_lm_at(proxy.api_base, dispatcher, tmp_path, monkeypatch)
        proxy.clear()
        prompt = HARD_PROMPT.format(marker=f"{RUN}-nothing-a2a-{agent_name}")

        async with _served(
            _a2a_app(dispatcher, workflow_state_redis_url), lifespan="on"
        ) as url:
            async with httpx.AsyncClient(base_url=url, timeout=300.0) as http:
                streamed = await http.post(
                    "/a2a/",
                    json=_a2a_request(agent_name, TENANT_NOTHING, prompt, stream=True),
                )
                sent = await http.post(
                    "/a2a/",
                    json=_a2a_request(agent_name, TENANT_NOTHING, prompt, stream=False),
                )

        assert streamed.status_code == 200
        events = _a2a_events(streamed.text)
        assert [
            (event["kind"], event["final"], event["status"]["state"])
            for event in events
        ] == [("status-update", True, "input-required")]
        assert sent.status_code == 200
        reply = _status_text(sent.json()["result"])
        final = _status_text(events[0])
        assert (sorted(final), final["type"]) == (["data", "type"], "final")
        # The dispatch path stamps the delivered answer onto its envelope; the
        # streamed envelope is otherwise the same object.
        assert reply == {**final["data"], "answer": NOTHING_TO_SEARCH_REPLY}
        assert {
            key: reply[key] for key in ("status", "agent", "message", "grounding")
        } == {
            "status": "success",
            "agent": agent_name,
            "message": NOTHING_TO_SEARCH_REPLY,
            "grounding": {
                "state": GROUNDING_NO_DEPLOYED_SCHEMA_FOR_PROFILE,
                "modalities": [],
                "profiles": [],
                "degraded_profiles": [],
                "degraded_query_rewrite": None,
                "undeployed_profiles": [GROUNDING_PROFILE],
                "result_count": 0,
            },
        }
        assert reply["result"][answer_field] == NOTHING_TO_SEARCH_REPLY
        assert proxy.recorded() == []


class TestFailedGroundingSearch:
    """A grounding search that fails is not "nothing to search": the streamed
    turn ends in the grounding error and the answer LM is never asked."""

    async def test_v1_stream_ends_in_the_grounding_error(
        self, app, dispatcher, proxy, tmp_path, monkeypatch
    ):
        _point_every_lm_at(proxy.api_base, dispatcher, tmp_path, monkeypatch)
        proxy.clear()
        prompt = HARD_PROMPT.format(marker=f"{RUN}-failing-v1")

        async with _served(app) as url:
            async with httpx.AsyncClient(base_url=url, timeout=300.0) as http:
                response = await http.post(
                    "/v1/chat/completions",
                    json=_body(prompt, stream=True),
                    headers=_auth(KEY_FAILING),
                )

        assert response.status_code == 200
        lines = _data_lines(response.text)
        assert [json.loads(line) for line in lines[:-1]] == [
            {
                "id": json.loads(lines[0])["id"],
                "object": "chat.completion.chunk",
                "created": json.loads(lines[0])["created"],
                "model": MODEL_NAME,
                "choices": [
                    {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
                ],
            },
            {
                "error": {
                    "message": GROUNDING_FAILURE_MESSAGE,
                    "type": "server_error",
                    "code": "internal_error",
                    "agent": AGENT,
                    "error_type": GROUNDING_FAILURE_TYPE,
                }
            },
        ]
        assert lines[-1] == "[DONE]"
        assert [request.get("stream") for request in proxy.recorded()] == (
            GROUNDING_FAILURE_LM_STREAM_FLAGS
        )

    async def test_a2a_stream_fails_the_task_with_the_grounding_error(
        self, dispatcher, proxy, tmp_path, monkeypatch, workflow_state_redis_url
    ):
        _point_every_lm_at(proxy.api_base, dispatcher, tmp_path, monkeypatch)
        proxy.clear()
        prompt = HARD_PROMPT.format(marker=f"{RUN}-failing-a2a")

        async with _served(
            _a2a_app(dispatcher, workflow_state_redis_url), lifespan="on"
        ) as url:
            async with httpx.AsyncClient(base_url=url, timeout=300.0) as http:
                response = await http.post(
                    "/a2a/", json=_a2a_request(AGENT, TENANT_FAILING, prompt, True)
                )

        assert response.status_code == 200
        events = _a2a_events(response.text)
        assert [
            (event["kind"], event["final"], event["status"]["state"])
            for event in events
        ] == [("status-update", True, "failed")]
        assert _status_text(events[0]) == {
            "type": "error",
            "agent": AGENT,
            "error_type": GROUNDING_FAILURE_TYPE,
            "message": (
                f"Agent '{AGENT}' streaming failed with {GROUNDING_FAILURE_TYPE}. "
                "See runtime logs for detail."
            ),
        }
        assert [request.get("stream") for request in proxy.recorded()] == (
            GROUNDING_FAILURE_LM_STREAM_FLAGS
        )


class TestLiveTokenStream:
    """A real LM's answer, streamed through the real route."""

    async def test_stream_equals_the_non_streamed_turn_for_the_same_request(
        self, client, proxy, tmp_path, monkeypatch
    ):
        _point_primary_at(proxy.api_base, tmp_path, monkeypatch)
        proxy.clear()
        prompt = HARD_PROMPT.format(marker=f"{RUN}-equality")

        streamed = await client.post(
            "/v1/chat/completions",
            json=_body(prompt, stream=True, stream_options={"include_usage": True}),
            headers=_auth(KEY_A),
        )
        assert streamed.status_code == 200
        assert streamed.headers["content-type"].startswith("text/event-stream")
        text = _assert_framing(streamed.text, usage_requested=True)

        upstream = proxy.recorded()
        assert [request["model"] for request in upstream] == [MODEL]
        assert [request.get("stream") for request in upstream] == [True]
        assert (
            _user_messages(upstream[0]).count(f"{RUN}-equality")
            == MARKER_COPIES_PER_REQUEST
        )

        plain = await client.post(
            "/v1/chat/completions",
            json=_body(prompt, stream=False),
            headers=_auth(KEY_A),
        )
        assert plain.status_code == 200
        assert len(proxy.recorded()) == 1
        assert text == plain.json()["choices"][0]["message"]["content"]
        assert text[-1] == "…"
        assert len(text) <= SUMMARY_CAP

        replay = await client.post(
            "/v1/chat/completions",
            json=_body(prompt, stream=True),
            headers=_auth(KEY_A),
        )
        assert replay.status_code == 200
        assert _assert_framing(replay.text, usage_requested=False) == text
        assert _deltas(replay.text) == [text]
        assert len(proxy.recorded()) == 1
        live = _deltas(streamed.text)
        assert live != [text]
        assert "".join(live) == text
        assert [delta for delta in live if not delta] == []


class TestLmFaults:
    """The LM boundary down or rejecting: a named error frame, then [DONE]."""

    async def test_dead_lm_port_ends_in_the_named_error_frame(
        self, client, tmp_path, monkeypatch
    ):
        _point_primary_at(f"http://127.0.0.1:{_free_port()}/v1", tmp_path, monkeypatch)
        prompt = HARD_PROMPT.format(marker=f"{RUN}-dead-port")

        started = time.monotonic()
        response = await client.post(
            "/v1/chat/completions",
            json=_body(prompt, stream=True),
            headers=_auth(KEY_A),
        )
        elapsed = time.monotonic() - started

        assert response.status_code == 200
        lines = _data_lines(response.text)
        assert json.loads(lines[0])["choices"][0]["delta"] == {"role": "assistant"}
        assert [json.loads(line) for line in lines[1:-1]] == [
            {
                "error": {
                    "message": (
                        f"{AGENT_CLASS} streaming failed with {LM_UNREACHABLE_ERROR_TYPE}. "
                        "See server logs for detail."
                    ),
                    "type": "server_error",
                    "code": "internal_error",
                    "agent": AGENT_CLASS,
                    "error_type": LM_UNREACHABLE_ERROR_TYPE,
                }
            }
        ]
        assert lines[-1] == "[DONE]"
        assert elapsed < DEAD_PORT_BUDGET_SECONDS

    async def test_lm_413_ends_in_an_error_frame_naming_the_status(
        self, client, tmp_path, monkeypatch
    ):
        rejecting = StatusServer(413, b"payload too large")
        try:
            _point_primary_at(rejecting.api_base, tmp_path, monkeypatch)
            prompt = HARD_PROMPT.format(marker=f"{RUN}-413")
            response = await client.post(
                "/v1/chat/completions",
                json=_body(prompt, stream=True),
                headers=_auth(KEY_A),
            )
        finally:
            rejecting.close()

        assert response.status_code == 200
        lines = _data_lines(response.text)
        assert json.loads(lines[0])["choices"][0]["delta"] == {"role": "assistant"}
        assert [json.loads(line) for line in lines[1:-1]] == [
            {
                "error": {
                    "message": (
                        f"{AGENT_CLASS} streaming failed with {LM_413_ERROR_TYPE} "
                        "(LM HTTP 413). See server logs for detail."
                    ),
                    "type": "server_error",
                    "code": "internal_error",
                    "agent": AGENT_CLASS,
                    "error_type": LM_413_ERROR_TYPE,
                }
            }
        ]
        assert lines[-1] == "[DONE]"
        assert rejecting.hits == 1


def _agent_turn_tasks() -> List[asyncio.Task]:
    """The agent turns running on this loop, found by the coroutine's name."""
    return [
        task
        for task in asyncio.all_tasks()
        if getattr(task.get_coro(), "__qualname__", "").endswith(
            "_stream_with_progress.<locals>._run_impl"
        )
    ]


class TestClientDisconnect:
    """A hang-up mid-stream stops the turn and leaves nothing behind."""

    async def test_hang_up_cancels_the_turn_without_an_error_or_a_continuation(
        self, app, proxy, tmp_path, monkeypatch, caplog, continuation_store
    ):
        _point_primary_at(proxy.api_base, tmp_path, monkeypatch)
        proxy.clear()
        caplog.set_level(logging.INFO)
        port = _free_port()
        server = uvicorn.Server(
            uvicorn.Config(
                app, host="127.0.0.1", port=port, lifespan="off", log_level="warning"
            )
        )
        serving = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.01)
        prompt = HARD_PROMPT.format(marker=f"{RUN}-hang-up")
        try:
            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{port}", timeout=300.0
            ) as http_client:
                async with http_client.stream(
                    "POST",
                    "/v1/chat/completions",
                    json=_body(prompt, stream=True),
                    headers=_auth(KEY_A),
                ) as response:
                    async for line in response.aiter_lines():
                        if line.startswith("data: ") and '"content"' in line:
                            break
                    running = _agent_turn_tasks()
                    assert len(running) == 1
                    hung_up_at = time.monotonic()
            deadline = hung_up_at + DISCONNECT_BUDGET_SECONDS
            while (
                _agent_turn_tasks() or openai_compat.in_flight_count()
            ) and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            assert _agent_turn_tasks() == []
            assert [task.cancelled() for task in running] == [True]
            assert openai_compat.in_flight_count() == 0
            assert await continuation_store.count() == 0
        finally:
            server.should_exit = True
            await serving

        messages = [record.getMessage() for record in caplog.records]
        assert [
            record.getMessage()
            for record in caplog.records
            if record.levelno >= logging.ERROR
        ] == []
        assert messages.count(f"chat.completions stream for {AGENT} cancelled") == 1
        assert [
            _user_messages(request).count(f"{RUN}-hang-up")
            for request in proxy.recorded()
        ] == [MARKER_COPIES_PER_REQUEST]


class TestConcurrentStreams:
    """Eight live streams for two tenants through one app."""

    async def test_no_token_cross_talk_and_the_loop_stays_free(
        self, client, proxy, tmp_path, monkeypatch
    ):
        _point_primary_at(proxy.api_base, tmp_path, monkeypatch)
        proxy.clear()
        construction_threads: List[threading.Thread] = []
        construct = SummarizerAgent.__init__

        def recording_init(agent, *args, **kwargs):
            construction_threads.append(threading.current_thread())
            construct(agent, *args, **kwargs)

        monkeypatch.setattr(SummarizerAgent, "__init__", recording_init)
        turns = [
            (key, HARD_PROMPT.format(marker=f"{RUN}-{tenant}-{index}"))
            for index in range(4)
            for key, tenant in ((KEY_A, TENANT_A), (KEY_B, TENANT_B))
        ]
        warmup = await client.post(
            "/v1/chat/completions",
            json=_body(HARD_PROMPT.format(marker=f"{RUN}-warmup"), stream=True),
            headers=_auth(KEY_A),
        )
        assert warmup.status_code == 200
        proxy.clear()
        construction_threads.clear()
        gaps: List[tuple] = []
        collections: List[tuple] = []
        lm_stream_tasks_on_loop: set = set()
        stop = asyncio.Event()

        def record_collection(phase: str, info: Dict[str, Any]) -> None:
            if phase == "start":
                collections.append((time.perf_counter(), None))
            elif collections:
                collections[-1] = (collections[-1][0], time.perf_counter())

        async def ticker() -> None:
            previous = time.perf_counter()
            while not stop.is_set():
                await asyncio.sleep(0.005)
                now = time.perf_counter()
                gaps.append((previous, now))
                previous = now
                lm_stream_tasks_on_loop.update(
                    id(task)
                    for task in asyncio.all_tasks()
                    if getattr(task.get_coro(), "__qualname__", "")
                    == LM_STREAM_TASK_QUALNAME
                )

        gc.callbacks.append(record_collection)
        ticking = asyncio.create_task(ticker())
        try:
            streamed = await asyncio.gather(
                *(
                    client.post(
                        "/v1/chat/completions",
                        json=_body(prompt, stream=True),
                        headers=_auth(key),
                    )
                    for key, prompt in turns
                )
            )
        finally:
            stop.set()
            await ticking
            gc.callbacks.remove(record_collection)

        assert [response.status_code for response in streamed] == [200] * 8
        texts = [_assert_framing(r.text, usage_requested=False) for r in streamed]
        markers = [prompt.split("]")[0][1:] for _, prompt in turns]
        upstream = proxy.recorded()
        assert sorted(
            marker
            for request in upstream
            for marker in markers
            if _user_messages(request).count(marker) == MARKER_COPIES_PER_REQUEST
        ) == sorted(markers)
        assert len(upstream) == 8

        plains = []
        for key, prompt in turns:
            plain = await client.post(
                "/v1/chat/completions",
                json=_body(prompt, stream=False),
                headers=_auth(key),
            )
            plains.append(plain.json()["choices"][0]["message"]["content"])
        assert len(proxy.recorded()) == 8
        assert texts == plains
        assert lm_stream_tasks_on_loop == set()
        assert len(construction_threads) == 16
        assert [
            thread
            for thread in construction_threads
            if thread is threading.main_thread()
        ] == []
        assert len({_frames(r.text)[0]["id"] for r in streamed}) == 8
        # A collection stops every thread; the part of a gap it spent is the
        # collector's, not a call holding the loop.
        pauses = [(begin, end) for begin, end in collections if end is not None]
        loop_gaps = [
            (end - begin)
            - sum(
                max(0.0, min(end, p_end) - max(begin, p_begin))
                for p_begin, p_end in pauses
            )
            for begin, end in gaps
        ]
        print(
            f"LOOP_MAX_GAP_MS={max(loop_gaps) * 1000:.3f} over {len(loop_gaps)} "
            f"ticks; with collections {max(e - b for b, e in gaps) * 1000:.3f}; "
            f"longest collection "
            f"{max((e - b for b, e in pauses), default=0.0) * 1000:.3f}"
        )
        assert max(loop_gaps) < LOOP_GAP_BUDGET_SECONDS
