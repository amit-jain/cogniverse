"""A registered agent served at its own address is sent its task over HTTP.

The dispatcher, the registry, the call class and the egress guard are the
served classes; the agent is a real HTTP service on a port of its own, so
every test names the exact request it received and the exact reply or error
the caller gets.
"""

from __future__ import annotations

import asyncio
import json
import socket
import threading
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest
import yaml
from fastapi import FastAPI

from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_core.registries.agent_registry import (
    AgentRegistry,
    NoAgentServesRouteError,
)
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import (
    RoutingConfigUnified,
    SystemConfig,
)
from cogniverse_foundation.config.utils import ConfigUtils
from cogniverse_foundation.telemetry.context import request_trace_context
from cogniverse_foundation.telemetry.request_degradation import (
    Degradation,
    collecting_degradations,
)
from cogniverse_runtime.agent_dispatcher import (
    ROUTE_AGENT_UNAVAILABLE,
    AgentDispatcher,
)
from cogniverse_runtime.registered_agent_calls import (
    REGISTERED_AGENTS_POLICY,
    RegisteredAgentCallError,
    RegisteredAgentCalls,
    agent_address,
    runtime_serves,
    served_elsewhere,
    task_body,
)
from cogniverse_runtime.sandbox_http import (
    EgressDeniedError,
    PolicyEnforcingTransport,
    runtime_addresses,
)
from tests.utils.agent_policies import SHIPPED_POLICIES, shipped_policies
from tests.utils.memory_store import InMemoryConfigStore
from tests.utils.recorded_endpoints import registered_agent_service
from tests.utils.shipped_agents import shipped_endpoint

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast, pytest.mark.asyncio]

TENANT = "acme:prod"
NOTES = "notes_agent"
QUESTION = "what do the notes say about the port"
TRACEPARENT = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
REPLY = {
    "status": "success",
    "agent": NOTES,
    "message": "Read 2 notes",
    "result": {"result": "Two notes give port 8090.", "confidence": 0.9},
}
NO_PATH = "Agent 'notes_agent' has no supported execution path (not in AGENT_CLASSES)"
NOT_ROUTED = (
    "Routed agent 'notes_agent' has no supported execution path (not in AGENT_CLASSES)"
)
# Every capability a shipped agent is registered with.
SHIPPED_CAPABILITIES = sorted(
    {
        capability
        for agent in json.loads(Path("configs/config.json").read_text())[
            "agents"
        ].values()
        for capability in agent["capabilities"]
    }
)


def _answers(reply=REPLY, status: int = 200):
    return status, json.dumps(reply).encode()


def _notes(
    url: str, timeout: int = 5, capabilities=("note_reading",), **fields
) -> AgentEndpoint:
    return AgentEndpoint(
        name=NOTES,
        url=url,
        capabilities=list(capabilities),
        process_endpoint="/tasks/send",
        timeout=timeout,
        **fields,
    )


def _dispatcher(*agents: AgentEndpoint, sandbox_manager=None, runtime_url=None):
    store = InMemoryConfigStore()
    store.initialize()
    config_manager = ConfigManager(store=store)
    config_manager.set_system_config(
        SystemConfig()
        if runtime_url is None
        else SystemConfig(agent_registry_url=runtime_url)
    )
    registry = AgentRegistry(tenant_id=TENANT, config_manager=config_manager)
    for agent in agents:
        registry.register_agent(agent)
    return AgentDispatcher(
        agent_registry=registry,
        config_manager=config_manager,
        schema_loader=MagicMock(),
        sandbox_manager=sandbox_manager,
    )


def _runs_here(dispatcher: AgentDispatcher, generic: bool = True) -> list:
    """Each of the runtime's own runners ``dispatcher`` runs from here on, by
    name: a runner that is run fails the dispatch. ``generic`` holds the
    runner of a class without one of its own to it as well."""
    ran: list = []

    def refusing(name: str):
        async def run(*args, **kwargs):
            ran.append(name)
            raise AssertionError(f"{name} ran in the runtime")

        return run

    for name in vars(AgentDispatcher):
        if name.startswith("_execute_") and name.endswith("_task"):
            setattr(dispatcher, name, refusing(name))
    if generic:
        dispatcher._execute_generic_agent = refusing("_execute_generic_agent")
    return ran


def _dead_port() -> int:
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    listener.close()
    return port


@pytest.fixture
async def closing():
    """Closes the calls of every dispatcher a test hands it."""
    opened: list = []
    yield opened.append
    for dispatcher in opened:
        await dispatcher.close_registered_agent_calls()


class TestWhichAgentsAnotherProcessServes:
    async def test_an_agent_is_served_elsewhere_without_a_class_at_another_address(
        self,
    ):
        runtime = runtime_addresses(
            SystemConfig(agent_registry_url="http://cogniverse-runtime:8000")
        )

        assert runtime == {("localhost", 8000), ("cogniverse-runtime", 8000)}
        assert (runtime_serves(NOTES), runtime_serves("coding_agent")) == (False, True)
        assert runtime_serves("coding") is True
        assert {
            url: served_elsewhere(_notes(url), runtime)
            for url in (
                "http://notes.example:9000",
                "http://cogniverse-runtime:9000",
                "http://cogniverse-runtime:8000",
                "http://localhost:8000",
                "https://cogniverse-runtime",
            )
        } == {
            "http://notes.example:9000": True,
            "http://cogniverse-runtime:9000": True,
            "http://cogniverse-runtime:8000": False,
            "http://localhost:8000": False,
            "https://cogniverse-runtime": True,
        }
        coder = AgentEndpoint(
            name="coding_agent", url="http://coder.example:9000", capabilities=[]
        )
        assert served_elsewhere(coder, runtime) is False

    async def test_the_task_carries_the_context_without_the_keys_the_runtime_keeps(
        self,
    ):
        context = {
            "tenant_id": TENANT,
            "search_results": [{"document_id": "document-port"}],
            "_artefact_overlay": object(),
        }

        assert task_body(NOTES, QUESTION, context) == {
            "agent_name": NOTES,
            "query": QUESTION,
            "context": {
                "tenant_id": TENANT,
                "search_results": [{"document_id": "document-port"}],
            },
        }
        assert agent_address(_notes("https://notes.example")) == "notes.example:443"


class TestADispatchToAnAgentServedElsewhere:
    async def test_the_reply_is_the_agents_and_the_agent_got_exactly_the_task(
        self, closing
    ):
        with registered_agent_service(_answers()) as (url, requests):
            dispatcher = _dispatcher(_notes(url))
            closing(dispatcher)
            with request_trace_context({"traceparent": TRACEPARENT}):
                reply = await dispatcher.dispatch(
                    NOTES,
                    QUESTION,
                    {
                        "tenant_id": TENANT,
                        "session_id": "sess-7",
                        "_artefact_overlay": object(),
                    },
                )

        assert reply == {**REPLY, "answer": "Two notes give port 8090."}
        [request] = requests
        assert request["path"] == "/tasks/send"
        assert request["headers"]["content-type"] == "application/json"
        assert request["headers"]["traceparent"] == TRACEPARENT
        assert request["body"] == {
            "agent_name": NOTES,
            "query": QUESTION,
            "context": {"tenant_id": TENANT, "session_id": "sess-7"},
        }

    async def test_the_fallbacks_the_reply_names_are_recorded_for_the_request(
        self, closing
    ):
        named = {
            **REPLY,
            "degradations": [{"reason": "notes_partial", "detail": "1 of 2 read"}],
        }
        with registered_agent_service(_answers(named)) as (url, _):
            dispatcher = _dispatcher(_notes(url))
            closing(dispatcher)
            with collecting_degradations() as collected:
                reply = await dispatcher.dispatch(
                    NOTES, QUESTION, {"tenant_id": TENANT}
                )

        assert reply == {**REPLY, "answer": "Two notes give port 8090."}
        assert collected == [Degradation("notes_partial", "1 of 2 read")]

    @pytest.mark.parametrize("capability", SHIPPED_CAPABILITIES)
    async def test_what_the_agent_is_registered_as_able_to_do_runs_nothing_here(
        self, closing, capability
    ):
        """Dispatched by name and as the agent a request is routed to."""
        with registered_agent_service(_answers()) as (url, requests):
            dispatcher = _dispatcher(_notes(url, capabilities=[capability]))
            closing(dispatcher)
            ran = _runs_here(dispatcher)
            reply = await dispatcher.dispatch(NOTES, QUESTION, {"tenant_id": TENANT})
            routed = await dispatcher._execute_downstream_agent(
                NOTES, QUESTION, TENANT, context={"session_id": "sess-7"}
            )

        assert ran == []
        assert reply == {**REPLY, "answer": "Two notes give port 8090."}
        assert routed == REPLY
        assert [request["body"] for request in requests] == [
            {"agent_name": NOTES, "query": QUESTION, "context": {"tenant_id": TENANT}},
            {
                "agent_name": NOTES,
                "query": QUESTION,
                "context": {"session_id": "sess-7", "tenant_id": TENANT},
            },
        ]

    async def test_a_request_routed_for_a_source_also_names_it_and_how_many_to_find(
        self, closing
    ):
        """As a search beside the routed source is asked
        (``TestASearchBesideTheRoutedSource``)."""
        with registered_agent_service(_answers()) as (url, requests):
            dispatcher = _dispatcher(_notes(url, capabilities=["retrieval"]))
            closing(dispatcher)
            ran = _runs_here(dispatcher)
            with request_trace_context({"traceparent": TRACEPARENT}):
                routed = await dispatcher._execute_downstream_agent(
                    NOTES,
                    QUESTION,
                    TENANT,
                    top_k=4,
                    context={"session_id": "sess-7", "_artefact_overlay": object()},
                    modality="document",
                )

        assert ran == []
        assert routed == REPLY
        [request] = requests
        assert (request["path"], request["headers"]["traceparent"]) == (
            "/tasks/send",
            TRACEPARENT,
        )
        assert request["body"] == {
            "agent_name": NOTES,
            "query": QUESTION,
            "context": {
                "session_id": "sess-7",
                "tenant_id": TENANT,
                "top_k": 4,
                "modality": "document",
            },
        }

    async def test_a_request_routed_to_the_agent_records_the_fallbacks_it_names(
        self, closing
    ):
        named = {
            **REPLY,
            "degradations": [{"reason": "notes_partial", "detail": "1 of 2 read"}],
        }
        with registered_agent_service(_answers(named)) as (url, _):
            dispatcher = _dispatcher(_notes(url, capabilities=["search"]))
            closing(dispatcher)
            with collecting_degradations() as collected:
                routed = await dispatcher._execute_downstream_agent(
                    NOTES, QUESTION, TENANT
                )

        assert routed == REPLY
        assert collected == [Degradation("notes_partial", "1 of 2 read")]

    async def test_a_stream_of_the_agent_is_its_whole_reply(self, closing):
        with registered_agent_service(_answers()) as (url, requests):
            dispatcher = _dispatcher(_notes(url, capabilities=["summarization"]))
            closing(dispatcher)
            ran = _runs_here(dispatcher)
            events = [
                event
                async for event in dispatcher.dispatch_stream(
                    NOTES, QUESTION, {"tenant_id": TENANT}
                )
            ]

        assert ran == []
        assert events == [
            {"type": "final", "data": {**REPLY, "answer": "Two notes give port 8090."}}
        ]
        assert [request["body"] for request in requests] == [
            {"agent_name": NOTES, "query": QUESTION, "context": {"tenant_id": TENANT}}
        ]
        assert await dispatcher.streams_its_dispatch(NOTES) is True

    @pytest.mark.parametrize("capability", SHIPPED_CAPABILITIES)
    async def test_no_capability_runs_an_agent_without_a_class_at_the_runtimes_address(
        self, closing, capability
    ):
        dispatcher = _dispatcher(
            _notes("http://localhost:8000", capabilities=[capability])
        )
        closing(dispatcher)
        ran = _runs_here(dispatcher, generic=False)

        with pytest.raises(ValueError) as refused:
            await dispatcher.dispatch(NOTES, QUESTION, {"tenant_id": TENANT})
        with pytest.raises(ValueError) as not_routed:
            await dispatcher._execute_downstream_agent(NOTES, QUESTION, TENANT)

        assert (str(refused.value), str(not_routed.value)) == (NO_PATH, NOT_ROUTED)
        assert ran == []
        assert await dispatcher.streams_its_dispatch(NOTES) is False
        assert (
            dispatcher.is_gateway_agent(NOTES),
            dispatcher.is_workflow_agent(NOTES),
            dispatcher.egress_endpoint_kinds(),
        ) == (False, False, {NOTES: frozenset({"llm"})})

    @pytest.mark.parametrize(
        "registered, runtime_url",
        [
            ("http://localhost:8000", None),
            (None, "served"),
            ("http://localhost:8000", "served"),
        ],
        ids=["default address", "configured address", "default beside configured"],
    )
    async def test_an_agent_without_a_class_at_the_runtimes_address_is_not_called(
        self, closing, registered, runtime_url
    ):
        """The runtime's address is the service of this test where it is
        configured, so a call to it would be received."""
        with registered_agent_service(_answers()) as (url, requests):
            dispatcher = _dispatcher(
                _notes(registered or url),
                runtime_url=url if runtime_url else None,
            )
            closing(dispatcher)
            with pytest.raises(ValueError) as refused:
                await dispatcher.dispatch(NOTES, QUESTION, {"tenant_id": TENANT})

        assert str(refused.value) == NO_PATH
        assert requests == []


class TestAnAgentThatGivesNoUsableReply:
    """Each is a named error carrying the agent, its address and the cause;
    none is an empty reply."""

    @pytest.mark.parametrize(
        "answer, kind, reason, cause, received",
        [
            (
                None,
                "unreachable",
                "ConnectError: All connection attempts failed",
                httpx.ConnectError,
                0,
            ),
            ((500, b'{"detail": "boom"}'), "http_error", "HTTP 500", type(None), 1),
            (
                (200, b"<html>busy</html>"),
                "reply_not_json",
                "the reply is not JSON",
                json.JSONDecodeError,
                1,
            ),
            (
                (200, b'["two notes"]'),
                "reply_not_object",
                "the reply is a JSON list, not an object",
                type(None),
                1,
            ),
        ],
        ids=["refuses the connection", "answers 500", "not JSON", "a JSON list"],
    )
    async def test_a_dispatch_raises_naming_the_agent_its_address_and_the_cause(
        self, closing, answer, kind, reason, cause, received
    ):
        with registered_agent_service(answer or _answers()) as (served, requests):
            url = served if answer else f"http://127.0.0.1:{_dead_port()}"
            dispatcher = _dispatcher(_notes(url))
            closing(dispatcher)
            with pytest.raises(RegisteredAgentCallError) as failed:
                await dispatcher.dispatch(NOTES, QUESTION, {"tenant_id": TENANT})

        address = url.removeprefix("http://")
        assert str(failed.value) == f"{NOTES} at {address}: {reason}"
        assert (failed.value.agent, failed.value.address, failed.value.kind) == (
            NOTES,
            address,
            kind,
        )
        assert type(failed.value.__cause__) is cause
        assert len(requests) == received

    async def test_a_routed_request_raises_the_same_error_and_runs_nothing_here(
        self, closing
    ):
        url = f"http://127.0.0.1:{_dead_port()}"
        dispatcher = _dispatcher(_notes(url, capabilities=["search", "summarization"]))
        closing(dispatcher)
        ran = _runs_here(dispatcher)
        with pytest.raises(RegisteredAgentCallError) as failed:
            await dispatcher._execute_downstream_agent(NOTES, QUESTION, TENANT)

        address = url.removeprefix("http://")
        assert str(failed.value) == (
            f"{NOTES} at {address}: ConnectError: All connection attempts failed"
        )
        assert (failed.value.agent, failed.value.address, failed.value.kind) == (
            NOTES,
            address,
            "unreachable",
        )
        assert type(failed.value.__cause__) is httpx.ConnectError
        assert ran == []

    async def test_an_agent_that_hangs_is_given_up_on_at_its_registered_timeout(
        self, closing
    ):
        release = threading.Event()

        def hangs(request):
            assert release.wait(30)
            return _answers()

        loop = asyncio.get_running_loop()
        with registered_agent_service(hangs) as (url, requests):
            dispatcher = _dispatcher(_notes(url, timeout=1))
            closing(dispatcher)
            started = loop.time()
            try:
                with pytest.raises(RegisteredAgentCallError) as failed:
                    await dispatcher.dispatch(NOTES, QUESTION, {"tenant_id": TENANT})
                elapsed = loop.time() - started
            finally:
                release.set()

        address = url.removeprefix("http://")
        assert str(failed.value) == f"{NOTES} at {address}: no reply within 1 s"
        assert failed.value.kind == "timed_out"
        assert isinstance(
            failed.value.__cause__, (TimeoutError, httpx.TimeoutException)
        )
        assert 1.0 <= elapsed < 5.0
        assert len(requests) == 1

    @pytest.mark.parametrize(
        "timeout, within, waited",
        [(30, 1.0, "1"), (1, 30.0, "1"), (30, 0.5, "0.5")],
        ids=["the caller's bound", "the registered timeout", "under a second"],
    )
    async def test_a_call_is_given_up_on_at_the_shorter_of_its_two_bounds(
        self, closing, timeout, within, waited
    ):
        release = threading.Event()

        def hangs(request):
            assert release.wait(30)
            return _answers()

        loop = asyncio.get_running_loop()
        with registered_agent_service(hangs) as (url, requests):
            agent = _notes(url, timeout=timeout)
            dispatcher = _dispatcher(agent)
            closing(dispatcher)
            started = loop.time()
            try:
                with pytest.raises(RegisteredAgentCallError) as failed:
                    await dispatcher._registered_agents.call(
                        agent, QUESTION, {"tenant_id": TENANT}, within=within
                    )
                elapsed = loop.time() - started
            finally:
                release.set()

        address = url.removeprefix("http://")
        assert str(failed.value) == (
            f"{NOTES} at {address}: no reply within {waited} s"
        )
        assert failed.value.kind == "timed_out"
        assert float(waited) <= elapsed < float(waited) + 4.0
        assert len(requests) == 1

    async def test_a_task_that_is_not_json_is_not_sent(self):
        built: list = []
        calls = RegisteredAgentCalls(lambda: built.append("client"))
        with registered_agent_service(_answers()) as (url, requests):
            with pytest.raises(RegisteredAgentCallError) as failed:
                await calls.call(_notes(url), QUESTION, {"found": {1, 2}})

        assert (failed.value.kind, failed.value.reason) == (
            "task_not_json",
            "the task is not JSON: Object of type set is not JSON serializable",
        )
        assert type(failed.value.__cause__) is TypeError
        assert (built, requests) == ([], [])

    async def test_the_process_route_answers_502_naming_the_agent_and_its_address(
        self, caplog
    ):
        from cogniverse_runtime.routers import agents as agents_router

        port = _dead_port()
        dispatcher = _dispatcher(_notes(f"http://127.0.0.1:{port}"))
        context = {"tenant_id": TENANT, "request_id": "req-7"}
        app = FastAPI()
        app.include_router(agents_router.router, prefix="/agents")
        saved = (agents_router._agent_registry, agents_router._dispatcher)
        agents_router._agent_registry = dispatcher._registry
        agents_router._dispatcher = dispatcher
        caplog.set_level("ERROR", logger="cogniverse_runtime.http_errors")
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://runtime"
            ) as client:
                answer = await client.post(
                    f"/agents/{NOTES}/process",
                    json={"agent_name": NOTES, "query": QUESTION, "context": context},
                )
                await agents_router.close_registered_agent_calls()
                closed = await client.post(
                    f"/agents/{NOTES}/process",
                    json={"agent_name": NOTES, "query": QUESTION, "context": context},
                )
        finally:
            agents_router._agent_registry, agents_router._dispatcher = saved

        address = f"127.0.0.1:{port}"
        assert (answer.status_code, answer.json()) == (
            502,
            {
                "detail": {
                    "error": "registered_agent_unavailable",
                    "message": (
                        f"Agent '{NOTES}', served at {address}, gave no usable "
                        "reply (unreachable)."
                    ),
                    "failure": "RegisteredAgentCallError",
                    "agent": NOTES,
                    "address": address,
                    "kind": "unreachable",
                    "request_id": "req-7",
                }
            },
        )
        assert (closed.status_code, closed.json()["detail"]["kind"]) == (502, "closed")
        assert [
            record.getMessage()
            for record in caplog.records
            if record.name == "cogniverse_runtime.http_errors"
        ] == [
            "registered_agent_unavailable: RegisteredAgentCallError: "
            f"{NOTES} at {address}: ConnectError: All connection attempts failed",
            "registered_agent_unavailable: RegisteredAgentCallError: "
            f"{NOTES} at {address}: the runtime is shutting down",
        ]


class TestTheEgressPolicyHoldsTheCalls:
    async def test_the_shipped_policy_allows_only_the_runtimes_own_address(self):
        policy = yaml.safe_load(
            (SHIPPED_POLICIES / f"{REGISTERED_AGENTS_POLICY}.yaml").read_text()
        )

        assert policy["network_policies"] == {
            "egress": [
                {
                    "host": "localhost",
                    "port": 8000,
                    "protocol": "tcp",
                    "comment": "Runtime A2A agent dispatch",
                }
            ],
            "deny_all_other": True,
        }

    async def test_an_address_off_the_allow_list_is_refused_before_it_is_called(
        self, closing, tmp_path
    ):
        with registered_agent_service(_answers()) as (url, requests):
            dispatcher = _dispatcher(
                _notes(url), sandbox_manager=shipped_policies(tmp_path)
            )
            closing(dispatcher)
            with pytest.raises(RegisteredAgentCallError) as failed:
                await dispatcher.dispatch(NOTES, QUESTION, {"tenant_id": TENANT})

        address = url.removeprefix("http://")
        assert str(failed.value) == (
            f"{NOTES} at {address}: egress to {address} is not allowed by "
            "configs/agent_policies/registered_agents.yaml"
        )
        assert failed.value.kind == "egress_denied"
        assert type(failed.value.__cause__) is EgressDeniedError
        assert requests == []
        client = dispatcher._registered_agents._client
        assert type(client._transport) is PolicyEnforcingTransport

    async def test_an_address_the_operator_added_is_called(self, closing, tmp_path):
        with registered_agent_service(_answers()) as (url, requests):
            port = int(url.rsplit(":", 1)[1])
            dispatcher = _dispatcher(
                _notes(url),
                sandbox_manager=shipped_policies(tmp_path, ("127.0.0.1", port)),
            )
            closing(dispatcher)
            reply = await dispatcher.dispatch(NOTES, QUESTION, {"tenant_id": TENANT})

        assert reply == {**REPLY, "answer": "Two notes give port 8090."}
        assert [request["body"]["query"] for request in requests] == [QUESTION]
        client = dispatcher._registered_agents._client
        assert type(client._transport) is PolicyEnforcingTransport

    async def test_without_a_sandbox_manager_the_client_is_unguarded(self, closing):
        with registered_agent_service(_answers()) as (url, _):
            dispatcher = _dispatcher(_notes(url))
            closing(dispatcher)
            await dispatcher.dispatch(NOTES, QUESTION, {"tenant_id": TENANT})

        client = dispatcher._registered_agents._client
        assert type(client._transport) is httpx.AsyncHTTPTransport


class TestOneClientForEveryCall:
    async def test_concurrent_first_calls_build_one_client(self):
        """Every call starts before the client exists. A second build would
        meet the first at the barrier; alone, the one build waits it out."""
        count = 8
        builds: list = []
        together = threading.Barrier(2)

        def build() -> httpx.AsyncClient:
            builds.append(threading.get_ident())
            try:
                together.wait(timeout=1.0)
            except threading.BrokenBarrierError:
                pass
            return httpx.AsyncClient()

        calls = RegisteredAgentCalls(build)
        with registered_agent_service(_answers()) as (url, requests):
            agent = _notes(url)
            replies = await asyncio.gather(
                *(calls.call(agent, f"question {n}", {}) for n in range(count))
            )
            await calls.aclose()

        assert len(builds) == 1
        assert replies == [REPLY] * count
        assert sorted(request["body"]["query"] for request in requests) == [
            f"question {n}" for n in range(count)
        ]

    async def test_closing_lets_the_call_in_flight_end_and_refuses_later_calls(self):
        received, release = threading.Event(), threading.Event()
        built: list = []
        order: list = []

        def held(request):
            received.set()
            assert release.wait(30)
            return _answers()

        def build() -> httpx.AsyncClient:
            built.append(httpx.AsyncClient())
            return built[-1]

        calls = RegisteredAgentCalls(build)
        with registered_agent_service(held) as (url, requests):
            agent = _notes(url)

            async def call():
                reply = await calls.call(agent, QUESTION, {})
                order.append(("answered", built[0].is_closed))
                return reply

            async def close():
                await calls.aclose()
                order.append(("closed", built[0].is_closed))

            try:
                calling = asyncio.create_task(call())
                assert await asyncio.to_thread(received.wait, 20)
                closing = asyncio.create_task(close())
                await asyncio.sleep(0.3)
                waiting = (list(order), closing.done(), built[0].is_closed)
                with pytest.raises(RegisteredAgentCallError) as refused:
                    await calls.call(agent, "asked while closing", {})
            finally:
                release.set()
            reply = await calling
            await closing
            with pytest.raises(RegisteredAgentCallError) as after:
                await calls.call(agent, "asked after the close", {})

        address = url.removeprefix("http://")
        assert waiting == ([], False, False)
        assert reply == REPLY
        assert order == [("answered", False), ("closed", True)]
        assert [(error.value.kind, str(error.value)) for error in (refused, after)] == [
            ("closed", f"{NOTES} at {address}: the runtime is shutting down")
        ] * 2
        assert [request["body"]["query"] for request in requests] == [QUESTION]
        assert len(built) == 1

    async def test_closing_cancels_a_call_still_running_after_its_drain(self):
        received, release = threading.Event(), threading.Event()
        built: list = []

        def held(request):
            received.set()
            assert release.wait(30)
            return _answers()

        def build() -> httpx.AsyncClient:
            built.append(httpx.AsyncClient())
            return built[-1]

        calls = RegisteredAgentCalls(build)
        with registered_agent_service(held) as (url, _):
            try:
                calling = asyncio.create_task(calls.call(_notes(url), QUESTION, {}))
                assert await asyncio.to_thread(received.wait, 20)
                await calls.aclose(drain_s=0.2)
                closed_with_call_ended = (calling.done(), built[0].is_closed)
                with pytest.raises(asyncio.CancelledError):
                    await calling
            finally:
                release.set()

        assert closed_with_call_ended == (True, True)

    async def test_closed_before_any_call_no_client_is_ever_built(self):
        built: list = []
        calls = RegisteredAgentCalls(lambda: built.append("client"))
        await calls.aclose()

        with registered_agent_service(_answers()) as (url, requests):
            with pytest.raises(RegisteredAgentCallError) as refused:
                await calls.call(_notes(url), QUESTION, {})

        assert refused.value.kind == "closed"
        assert (built, requests) == ([], [])


class TestTheAgentsTheRouterMayNameForAStep:
    async def test_a_described_agent_another_process_serves_is_one_of_them(
        self, monkeypatch, tmp_path
    ):
        """Registered beside the coder, which the runtime runs: an agent
        another process serves that its registration describes, one the
        tenant's configuration describes too, one nothing describes, one the
        configuration disables, one that routes requests itself, and one
        without a class registered at the runtime's own address."""
        from cogniverse_runtime.agent_dispatcher import step_can_fill

        shipped = json.loads(Path("configs/config.json").read_text())
        shipped["agents"]["ledger_agent"] = {
            "description": "Reads the ledger, as the tenant describes it.",
            "enabled": True,
        }
        shipped["agents"]["paused_agent"] = {"enabled": False}
        deployed = tmp_path / "config.json"
        deployed.write_text(json.dumps(shipped))
        monkeypatch.setattr(
            ConfigUtils, "_discover_config_file", staticmethod(lambda: deployed)
        )

        def elsewhere(name: str, *capabilities: str, description: str = ""):
            return AgentEndpoint(
                name=name,
                url="http://agents.example:9000",
                capabilities=list(capabilities),
                description=description,
            )

        dispatcher = _dispatcher(
            AgentEndpoint(
                name="coding_agent",
                url="http://localhost:8000",
                capabilities=["coding"],
            ),
            elsewhere(NOTES, "note_reading", description="Reads the tenant's notes."),
            elsewhere("ledger_agent", description="What its registration says."),
            elsewhere("silent_agent"),
            elsewhere("paused_agent", description="Reads the paused queue."),
            elsewhere("front_agent", "gateway", description="Routes requests."),
            AgentEndpoint(
                name="lookup_agent",
                url="http://agents.example:9000",
                capabilities=["retrieval"],
                modalities=["document"],
                description="Searches the tenant's ledger.",
            ),
            shipped_endpoint("search_agent"),
            shipped_endpoint("summarizer_agent"),
            shipped_endpoint("detailed_report_agent"),
            AgentEndpoint(
                name="local_agent",
                url="http://localhost:8000",
                capabilities=[],
                description="Has no class in this runtime.",
            ),
        )

        assert dispatcher._plan_step_agents(TENANT) == {
            "coding_agent": shipped["agents"]["coding_agent"]["description"],
            NOTES: "Reads the tenant's notes.",
            "ledger_agent": "Reads the ledger, as the tenant describes it.",
        }
        assert {name: step_can_fill(name) for name in dispatcher._registry.agents} == {
            "coding_agent": True,
            NOTES: False,
            "ledger_agent": False,
            "silent_agent": False,
            "paused_agent": False,
            "front_agent": False,
            "lookup_agent": False,
            "search_agent": True,
            "summarizer_agent": True,
            "detailed_report_agent": True,
            "local_agent": False,
        }


OTHER_TENANT = "globex:prod"
DOCUMENT_ROUTE = "document:raw_results"
FOUND = {
    "status": "success",
    "agent": NOTES,
    "message": "Found 1 results",
    "results_count": 1,
    "results": [{"document_id": "note-7", "content": "The port is 8090."}],
}
NOT_SERVED = "ghost_agent does not serve document:raw_results; routed to document_agent"
NO_DOCUMENT_SEARCH = (
    "No registered agent serves raw_results for document: none declares the "
    "modality 'document' with the capability 'retrieval'"
)


def _searches_documents(url: str, name: str = NOTES) -> AgentEndpoint:
    return AgentEndpoint(
        name=name,
        url=url,
        capabilities=["retrieval"],
        modalities=["document"],
        process_endpoint="/tasks/send",
        timeout=5,
    )


def _prefers(dispatcher: AgentDispatcher, tenant_id: str, **route_agents) -> None:
    dispatcher._config_manager.set_routing_config(
        RoutingConfigUnified(
            tenant_id=tenant_id,
            route_agents={
                route.replace("__", ":"): agent for route, agent in route_agents.items()
            },
        )
    )


def _deployed(monkeypatch, tmp_path, **agents) -> None:
    """Serve the shipped configuration with ``agents`` entries laid over it."""
    shipped = json.loads(Path("configs/config.json").read_text())
    for name, entry in agents.items():
        shipped["agents"][name] = {**shipped["agents"].get(name, {}), **entry}
    deployed = tmp_path / "config.json"
    deployed.write_text(json.dumps(shipped))
    monkeypatch.setattr(
        ConfigUtils, "_discover_config_file", staticmethod(lambda: deployed)
    )


class TestTheAgentARouteGoesTo:
    async def test_each_tenant_gets_the_agent_its_routing_configuration_names(
        self, closing
    ):
        dispatcher = _dispatcher(
            shipped_endpoint("document_agent"),
            shipped_endpoint("summarizer_agent"),
            _searches_documents("http://agents.example:9000"),
        )
        closing(dispatcher)
        _prefers(dispatcher, TENANT, document__raw_results=NOTES)

        with collecting_degradations() as collected:
            routed = {
                (tenant, form): await dispatcher._route_agent(tenant, "document", form)
                for tenant in (TENANT, OTHER_TENANT)
                for form in ("raw_results", "summary")
            }

        assert routed == {
            (TENANT, "raw_results"): NOTES,
            (TENANT, "summary"): "summarizer_agent",
            (OTHER_TENANT, "raw_results"): "document_agent",
            (OTHER_TENANT, "summary"): "summarizer_agent",
        }
        assert collected == []

    async def test_an_agent_the_configuration_disables_serves_no_route(
        self, closing, monkeypatch, tmp_path
    ):
        _deployed(monkeypatch, tmp_path, document_agent={"enabled": False})
        dispatcher = _dispatcher(
            shipped_endpoint("document_agent"),
            _searches_documents("http://agents.example:9000"),
        )
        closing(dispatcher)

        assert [
            await dispatcher._route_agent(tenant, "document", "raw_results")
            for tenant in (TENANT, OTHER_TENANT)
        ] == [NOTES, NOTES]

    async def test_a_preferred_agent_that_does_not_serve_the_route_is_named_once(
        self, closing, caplog
    ):
        dispatcher = _dispatcher(shipped_endpoint("document_agent"))
        closing(dispatcher)
        _prefers(dispatcher, TENANT, document__raw_results="ghost_agent")

        with (
            caplog.at_level("WARNING", logger="cogniverse_runtime.agent_dispatcher"),
            collecting_degradations() as collected,
        ):
            routes = await dispatcher._tenant_routes(TENANT)
            routed = [
                routes.agent("document"),
                await dispatcher._route_agent(TENANT, "document", "raw_results"),
                await dispatcher._route_agent(OTHER_TENANT, "document", "raw_results"),
            ]

        assert routed == ["document_agent"] * 3
        assert collected == [Degradation(ROUTE_AGENT_UNAVAILABLE, NOT_SERVED)]
        assert [record.getMessage() for record in caplog.records] == [
            f"Route preference of tenant {TENANT} not served: {NOT_SERVED}"
        ]

    async def test_a_route_no_agent_serves_raises_naming_it(self, closing):
        dispatcher = _dispatcher(shipped_endpoint("summarizer_agent"))
        closing(dispatcher)
        _prefers(dispatcher, TENANT, document__raw_results=NOTES)

        with pytest.raises(NoAgentServesRouteError) as raised:
            await dispatcher._route_agent(TENANT, "document", "raw_results")

        assert (str(raised.value), raised.value.source, raised.value.form) == (
            NO_DOCUMENT_SEARCH,
            "document",
            "raw_results",
        )

    async def test_a_config_store_that_cannot_answer_fails_the_route(self, closing):
        from cogniverse_sdk.interfaces.config_store import ConfigStoreUnavailableError

        dispatcher = _dispatcher(shipped_endpoint("document_agent"))
        closing(dispatcher)
        store = dispatcher._config_manager.store
        read = store.get_config

        def down(*args, **kwargs):
            raise ConfigStoreUnavailableError("config store at vespa.test:8080 is down")

        store.get_config = down
        try:
            with pytest.raises(ConfigStoreUnavailableError) as raised:
                await dispatcher._route_agent(TENANT, "document", "raw_results")
        finally:
            store.get_config = read

        assert str(raised.value) == "config store at vespa.test:8080 is down"

    async def test_a_hung_config_store_holds_the_route_and_not_the_loop(self, closing):
        from cogniverse_sdk.interfaces.config_store import ConfigStoreUnavailableError

        dispatcher = _dispatcher(shipped_endpoint("document_agent"))
        closing(dispatcher)
        store = dispatcher._config_manager.store
        read = store.get_config
        reached, released = threading.Event(), threading.Event()

        def hung(*args, **kwargs):
            reached.set()
            released.wait(timeout=30)
            raise ConfigStoreUnavailableError("config store read timed out after 30 s")

        store.get_config = hung
        try:
            routing = asyncio.create_task(
                dispatcher._route_agent(TENANT, "document", "raw_results")
            )
            await asyncio.to_thread(reached.wait, 10)
            await asyncio.sleep(0.05)
            held = (reached.is_set(), routing.done())
            released.set()
            with pytest.raises(ConfigStoreUnavailableError) as raised:
                await routing
        finally:
            released.set()
            store.get_config = read

        assert held == (True, False)
        assert str(raised.value) == "config store read timed out after 30 s"


class TestASearchBesideTheRoutedSource:
    async def test_the_preferred_agent_served_elsewhere_gets_exactly_the_search(
        self, closing
    ):
        with registered_agent_service(_answers(FOUND)) as (url, requests):
            dispatcher = _dispatcher(
                shipped_endpoint("document_agent"), _searches_documents(url)
            )
            closing(dispatcher)
            ran = _runs_here(dispatcher)
            _prefers(dispatcher, TENANT, document__raw_results=NOTES)
            with request_trace_context({"traceparent": TRACEPARENT}):
                reply = await dispatcher._search_beside(
                    "document",
                    QUESTION,
                    TENANT,
                    4,
                    None,
                    {"session_id": "sess-7", "_artefact_overlay": object()},
                )

        assert reply == FOUND
        assert ran == []
        [request] = requests
        assert (request["path"], request["headers"]["traceparent"]) == (
            "/tasks/send",
            TRACEPARENT,
        )
        assert request["body"] == {
            "agent_name": NOTES,
            "query": QUESTION,
            "context": {
                "session_id": "sess-7",
                "tenant_id": TENANT,
                "top_k": 4,
                "modality": "document",
            },
        }

    async def test_a_tenant_without_the_preference_is_searched_by_the_built_in(
        self, closing
    ):
        with registered_agent_service(_answers(FOUND)) as (url, requests):
            dispatcher = _dispatcher(
                shipped_endpoint("document_agent"), _searches_documents(url)
            )
            closing(dispatcher)
            _prefers(dispatcher, TENANT, document__raw_results=NOTES)
            searched: list = []

            async def documents(query, tenant_id, top_k):
                searched.append((query, tenant_id, top_k))
                return {"agent": "document_agent", "results": [], "results_count": 0}

            dispatcher._execute_document_search_task = documents
            reply = await dispatcher._search_beside(
                "document", QUESTION, OTHER_TENANT, 4, None, {}
            )

        assert reply == {"agent": "document_agent", "results": [], "results_count": 0}
        assert searched == [(QUESTION, OTHER_TENANT, 4)]
        assert requests == []

    async def test_a_source_no_agent_searches_is_named_as_degraded(self, closing):
        dispatcher = _dispatcher(shipped_endpoint("summarizer_agent"))
        closing(dispatcher)
        ran = _runs_here(dispatcher)

        with collecting_degradations() as collected:
            reply = await dispatcher._search_beside(
                "document", QUESTION, TENANT, 4, None, {}
            )

        reason = (
            f"document search failed: NoAgentServesRouteError: {NO_DOCUMENT_SEARCH}"
        )
        assert reply == {"degraded": reason}
        assert collected == [Degradation("document_search_failed", reason)]
        assert ran == []
