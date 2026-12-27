"""Calls to a registered agent served at its own address.

An agent registered over HTTP whose class this runtime does not hold is
served by the process at its registered URL. The dispatcher sends such an
agent its task as one POST to that URL and takes the JSON object it answers
with as the agent's reply.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from typing import Any, Callable, Dict, FrozenSet, Optional, Set

import httpx

from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_foundation.telemetry.context import trace_headers
from cogniverse_runtime.sandbox_http import Address, EgressDeniedError, url_address

logger = logging.getLogger(__name__)

# The egress policy the calls are held to: configs/agent_policies/<name>.yaml.
REGISTERED_AGENTS_POLICY = "registered_agents"
CONNECT_TIMEOUT_S = 10.0
# How long closing waits for calls in flight before it cancels them.
CLOSE_DRAIN_S = 10.0


class RegisteredAgentCallError(RuntimeError):
    """A registered agent served at its own address gave no usable reply.

    ``kind`` names why, from a fixed vocabulary: ``egress_denied``,
    ``unreachable``, ``timed_out``, ``http_error``, ``reply_not_json``,
    ``reply_not_object``, ``reply_outside_schema``, ``task_not_json`` or
    ``closed``."""

    def __init__(self, agent: str, address: str, kind: str, reason: str) -> None:
        super().__init__(f"{agent} at {address}: {reason}")
        self.agent = agent
        self.address = address
        self.kind = kind
        self.reason = reason


def registered_class(agent_name: str) -> Optional[str]:
    """The ``module:Class`` this runtime runs ``agent_name`` with
    (``ConfigLoader.AGENT_CLASSES``), a name without its ``_agent`` suffix
    included; None when it holds none."""
    from cogniverse_runtime.config_loader import ConfigLoader

    classes = ConfigLoader.AGENT_CLASSES
    return classes.get(agent_name) or classes.get(f"{agent_name}_agent")


def runtime_serves(agent_name: str) -> bool:
    """Whether this runtime holds a class to run ``agent_name`` with."""
    return registered_class(agent_name) is not None


def served_elsewhere(agent: AgentEndpoint, runtime: FrozenSet[Address]) -> bool:
    """Whether ``agent`` is served by another process: this runtime holds no
    class for it and its registered address is none of the ``runtime``'s own
    (``runtime_addresses``)."""
    return not runtime_serves(agent.name) and url_address(agent.url) not in runtime


def agent_address(agent: AgentEndpoint) -> str:
    """``host:port`` that ``agent``'s registered URL dials."""
    host, port = url_address(agent.url)
    return f"{host}:{port}"


def task_body(agent_name: str, query: str, context: Dict[str, Any]) -> Dict[str, Any]:
    """What a registered agent is sent: its name, the query and the dispatch
    context without the keys this process keeps to itself (``_``-prefixed)."""
    return {
        "agent_name": agent_name,
        "query": query,
        "context": {
            key: value for key, value in context.items() if not key.startswith("_")
        },
    }


class RegisteredAgentCalls:
    """Sends tasks to registered agents served at their own address, over
    one pooled HTTP client built by ``build_client`` on the first call."""

    def __init__(self, build_client: Callable[[], httpx.AsyncClient]) -> None:
        self._build_client = build_client
        self._client: Optional[httpx.AsyncClient] = None
        self._closed = False
        self._lock = threading.Lock()
        self._in_flight: Set["asyncio.Task[Any]"] = set()
        self._idle = asyncio.Event()
        self._idle.set()

    def _pooled_client(self) -> Optional[httpx.AsyncClient]:
        """The client, built once; None once closed. Blocking: the build
        reads the system config."""
        with self._lock:
            if self._closed:
                return None
            if self._client is None:
                self._client = self._build_client()
            return self._client

    def _take_client(self) -> Optional[httpx.AsyncClient]:
        with self._lock:
            client, self._client = self._client, None
            return client

    async def call(
        self,
        agent: AgentEndpoint,
        query: str,
        context: Dict[str, Any],
        *,
        within: Optional[float] = None,
    ) -> Dict[str, Any]:
        """``agent``'s reply to ``query``: the JSON object its process
        endpoint answers the task with, within the agent's registered
        timeout, or ``within`` seconds when that is shorter.

        Raises:
            RegisteredAgentCallError: the task cannot be sent as JSON; the
                address is outside the egress policy, cannot be reached,
                answers with an error status, with anything but a JSON
                object, or not in time; or the runtime is shutting down.
        """
        address = agent_address(agent)
        timeout = agent.timeout if within is None else min(agent.timeout, within)

        def failed(kind: str, reason: str) -> RegisteredAgentCallError:
            return RegisteredAgentCallError(agent.name, address, kind, reason)

        try:
            task = json.dumps(task_body(agent.name, query, context))
        except (TypeError, ValueError) as unsendable:
            raise failed(
                "task_not_json", f"the task is not JSON: {unsendable}"
            ) from unsendable
        client = self._client or await asyncio.to_thread(self._pooled_client)
        if client is None or self._closed:
            raise failed("closed", "the runtime is shutting down")
        calling = asyncio.current_task()
        self._in_flight.add(calling)
        self._idle.clear()
        try:
            async with asyncio.timeout(timeout):
                response = await client.post(
                    f"{agent.url.rstrip('/')}/{agent.process_endpoint.lstrip('/')}",
                    content=task,
                    headers={**trace_headers(), "Content-Type": "application/json"},
                    timeout=httpx.Timeout(timeout, connect=CONNECT_TIMEOUT_S),
                )
        except EgressDeniedError as denied:
            raise failed(
                "egress_denied",
                f"egress to {denied.host}:{denied.port} is not allowed by "
                f"configs/agent_policies/{REGISTERED_AGENTS_POLICY}.yaml",
            ) from denied
        except (TimeoutError, httpx.TimeoutException) as late:
            raise failed("timed_out", f"no reply within {timeout:g} s") from late
        except httpx.RequestError as unreachable:
            raise failed(
                "unreachable", f"{type(unreachable).__name__}: {unreachable}"
            ) from unreachable
        finally:
            self._in_flight.discard(calling)
            if not self._in_flight:
                self._idle.set()
        if response.is_error:
            raise failed("http_error", f"HTTP {response.status_code}")
        try:
            reply = response.json()
        except ValueError as unreadable:
            raise failed("reply_not_json", "the reply is not JSON") from unreadable
        if not isinstance(reply, dict):
            raise failed(
                "reply_not_object",
                f"the reply is a JSON {type(reply).__name__}, not an object",
            )
        return reply

    async def aclose(self, drain_s: float = CLOSE_DRAIN_S) -> None:
        """Refuse later calls, let the calls in flight end for ``drain_s``,
        cancel those still running, then close the pooled client."""
        self._closed = True
        try:
            async with asyncio.timeout(drain_s):
                await self._idle.wait()
        except TimeoutError:
            logger.warning(
                "Shutdown cancels %d call(s) to registered agents still "
                "running after %.1fs",
                len(self._in_flight),
                drain_s,
            )
            for calling in tuple(self._in_flight):
                calling.cancel()
            await self._idle.wait()
        client = await asyncio.to_thread(self._take_client)
        if client is not None:
            await client.aclose()
