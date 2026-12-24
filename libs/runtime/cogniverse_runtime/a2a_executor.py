"""A2A Protocol executor — bridges a2a-sdk to in-process agent dispatch.

Implements the AgentExecutor interface from the official a2a-sdk so that
external A2A clients can call cogniverse agents via JSON-RPC 2.0.

Streaming: Agents that support streaming (e.g., SummarizerAgent) emit
intermediate progress events to the A2A EventQueue during execution.
Clients using /tasks/sendSubscribe receive these as SSE events.

Multi-turn support: Extracts conversation history from Task.history
(kept by the shared task store when contextId is reused) and threads
it through the dispatcher so agents can reason over prior turns.
"""

import contextlib
import json
import logging
from typing import Any, Dict, List, Optional

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.types import Message, TaskState, TaskStatus, TaskStatusUpdateEvent
from a2a.utils import get_message_text, new_agent_text_message

from cogniverse_agents._coercion import coerce_bool, coerce_int
from cogniverse_core.agents.base import (
    failure_event,
    leaf_exceptions,
    progress_then_result,
)
from cogniverse_core.common.tenant_utils import require_tenant_id
from cogniverse_core.events import TaskCancelled
from cogniverse_core.registries.agent_registry import AgentRegistryUnavailableError
from cogniverse_foundation.telemetry.context import request_trace_context
from cogniverse_runtime.agent_dispatcher import (
    AgentDispatcher,
    NothingToSearch,
    cancelled_workflow_envelope,
)
from cogniverse_runtime.harness_turn import _raise_if_error
from cogniverse_runtime.reply_progress import ANSWER_CONTEXT_KEY

logger = logging.getLogger(__name__)


async def stream_agent_events(
    dispatcher: AgentDispatcher,
    agent_name: str,
    query: str,
    tenant_id: str,
    context: Optional[Dict[str, Any]] = None,
    request_seed: str = "",
    top_k: int = 10,
):
    """Stream one agent's events; a workflow agent's run is reported as a
    workflow task (``AgentDispatcher.workflow_run``).

    A workflow's final or error event is delivered after its task ended, and
    a workflow that stopped at a cancellation ends with a final event carrying
    the cancelled-workflow result. The gateway's stream is its whole request
    (``_gateway_request_events``); ``top_k`` is how many hits that returns.

    ``context["learn"]`` binds the stream as it does ``AgentDispatcher.dispatch``.
    """
    from cogniverse_agents.memory_aware_mixin import learning_from, request_learning

    with request_learning(learning_from(context or {})):
        if dispatcher.is_gateway_agent(agent_name):
            events = _gateway_request_events(
                dispatcher, agent_name, query, tenant_id, context, request_seed, top_k
            )
        else:
            events = _agent_events(
                dispatcher, agent_name, query, tenant_id, context, request_seed
            )
        if not dispatcher.is_workflow_agent(agent_name):
            async with contextlib.aclosing(events):
                async for event in events:
                    yield event
            return
        terminal: Optional[Dict[str, Any]] = None
        try:
            async with dispatcher.workflow_run(agent_name, context, tenant_id) as run:
                async with contextlib.aclosing(events):
                    async for event in events:
                        event_type = event.get("type")
                        if (
                            run is not None
                            and event_type == "error"
                            and event.get("error_type") == TaskCancelled.__name__
                        ):
                            raise TaskCancelled(
                                run.workflow_id, run.queue.cancellation_token.reason
                            )
                        if event_type in ("final", "error"):
                            if run is not None and event_type == "error":
                                run.error = str(event.get("error_type") or "error")
                            terminal = event
                            break
                        yield event
        except TaskCancelled as cancelled:
            yield {
                "type": "final",
                "data": cancelled_workflow_envelope(agent_name, cancelled),
            }
            return
        if terminal is not None:
            yield terminal


async def _gateway_request_events(
    dispatcher: AgentDispatcher,
    agent_name: str,
    query: str,
    tenant_id: str,
    context: Optional[Dict[str, Any]],
    request_seed: str,
    top_k: int,
):
    """A gateway request, dispatched as a non-streamed one is, as events: the
    progress it reports, among it its hits and answer as they are ready
    (``reply_progress``), then a ``final`` event with the reply ``dispatch``
    returned, or an ``error`` event when it failed. Closing the stream cancels
    the dispatch."""
    context = {**(context or {}), "tenant_id": tenant_id}
    if request_seed:
        context.setdefault("request_id", request_seed)
    async with contextlib.aclosing(
        progress_then_result(
            lambda: dispatcher.dispatch(
                agent_name=agent_name, query=query, context=context, top_k=top_k
            ),
            f"Streamed gateway request for tenant {tenant_id}",
        )
    ) as events:
        try:
            async for kind, value in events:
                yield value if kind == "progress" else {"type": "final", "data": value}
        except Exception as exc:
            yield failure_event(agent_name, exc)


async def _agent_events(
    dispatcher: AgentDispatcher,
    agent_name: str,
    query: str,
    tenant_id: str,
    context: Optional[Dict[str, Any]] = None,
    request_seed: str = "",
):
    """Prepare memory, graph, prompt overlay and LM context for one agent stream."""
    import asyncio

    conversation_history = (context or {}).get("conversation_history") or []
    if conversation_history:
        query = await dispatcher._rewrite_query_with_history(
            query, conversation_history
        )
    try:
        agent, typed_input = await dispatcher.create_streaming_agent(
            agent_name, query, tenant_id, context=context
        )
    except NothingToSearch as answered:
        yield {"type": "final", "data": answered.reply}
        return
    validate_attachments = getattr(agent, "validate_attachments", None)
    if validate_attachments is not None:
        validate_attachments(typed_input)
    await asyncio.to_thread(dispatcher._init_agent_memory, agent, agent_name, tenant_id)
    await asyncio.to_thread(dispatcher._bind_graph_manager, agent, tenant_id)
    if request_seed:
        overlay = await dispatcher.resolve_artefact_for_request(
            agent_name, tenant_id, request_seed=request_seed
        )
        if overlay is not None:
            dispatcher._apply_artefact_overlay(agent, {"_artefact_overlay": overlay})
    agent_lm = getattr(agent, "_dspy_lm", None)
    if agent_lm is not None:
        import dspy

        lm_ctx = dspy.context(lm=agent_lm)
    else:
        lm_ctx = contextlib.nullcontext()
    with lm_ctx:
        async with contextlib.aclosing(
            await agent.process(typed_input, stream=True)
        ) as events:
            async for event in events:
                yield event


def _unwrap_exc(exc: BaseException) -> str:
    """Flatten an ExceptionGroup (anyio/asyncio TaskGroup) to the real leaf
    failures. ``str(group)`` is only 'unhandled errors in a TaskGroup (N
    sub-exceptions)', which hides what actually broke."""
    return "; ".join(f"{type(e).__name__}: {e}" for e in leaf_exceptions(exc))


def _failure_text(agent_name: str, exc: BaseException) -> str:
    """The final event body of a task whose dispatch failed: the agent and
    the exception type; the exception text stays in the runtime log."""
    return json.dumps(
        {
            "type": "error",
            "agent": agent_name,
            "error_type": type(exc).__name__,
            "message": (
                f"Agent '{agent_name}' failed with {type(exc).__name__}. "
                "See runtime logs for detail."
            ),
        }
    )


# All agents support streaming via emit_progress() and call_dspy()
_STREAMING_CAPABILITIES = frozenset(
    {
        "summarization",
        "text_generation",
        "routing",
        "search",
        "video_search",
        "retrieval",
        "detailed_report",
        "orchestration",
        "planning",
        "query_enhancement",
        "entity_extraction",
        "profile_selection",
        "image_search",
        "visual_analysis",
        "audio_analysis",
        "transcription",
        "document_analysis",
        "pdf_processing",
        "coding",
        # GatewayAgent's capabilities are ``gateway`` + ``classification``.
        # Without these in the streaming set the executor falls through to
        # the single-event path; clients subscribed to /a2a/ message/stream
        # then never see emit_progress() events from the GLiNER classifier
        # or downstream dispatch.
        "gateway",
        "classification",
    }
)


class CogniverseAgentExecutor(AgentExecutor):
    """Bridges the a2a-sdk AgentExecutor to the internal AgentDispatcher.

    Extracts agent_name + query from the incoming A2A message, dispatches
    to the correct in-process agent, and enqueues the result as an A2A
    text message.

    Streaming: For agents with streaming capabilities, emits intermediate
    TaskStatusUpdateEvents (state=working, final=False) followed by a
    terminal event (state=input_required, final=True) that ends the SSE
    stream. Clients using /tasks/sendSubscribe receive these as SSE.

    Multi-turn: When the same contextId is reused across calls,
    Task.history accumulates previous messages. This executor extracts
    them into a flat list of ConversationTurn dicts and passes them
    through the context dict.
    """

    def __init__(self, dispatcher: AgentDispatcher) -> None:
        self._dispatcher = dispatcher

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Handle an incoming A2A message/send request.

        For streaming-capable agents (summarization, text_generation),
        emits intermediate progress events to the queue during execution.
        Non-streaming agents emit a single final event.
        """
        user_text = context.get_user_input()
        metadata = context.metadata

        agent_name = metadata.get("agent_name", "")
        query = metadata.get("query", user_text)
        tenant_id = require_tenant_id(
            metadata.get("tenant_id"), source="A2A request metadata"
        )
        # Untrusted request metadata: a peer sending top_k null/""/"many" or
        # stream "false" must not crash execute() or silently flip streaming on.
        top_k = coerce_int(metadata.get("top_k", 10), 10)
        stream = coerce_bool(metadata.get("stream", False), False)

        if not agent_name:
            agent_name = self._infer_agent_from_text(user_text)

        # A stateful client (the code REPL) that tracks its own turns sends them
        # in the message metadata; prefer that. Otherwise derive history from the
        # task's a2a-sdk accumulation (keyed by contextId + taskId).
        conversation_history = self._client_history(context)
        if conversation_history is None:
            conversation_history = self._extract_conversation_history(context)
        task_context: Dict[str, Any] = {
            "tenant_id": tenant_id,
            "context_id": context.context_id,
            "conversation_history": conversation_history,
            # Session-sticky seed for canary/variant bucketing; the dispatcher
            # reads context["request_id"]. context_id keeps a conversation in
            # one bucket, task_id falls back for one-shot tasks.
            "request_id": context.context_id or context.task_id or "",
        }
        # As sent: a value that is not a boolean fails the task.
        if "learn" in metadata:
            task_context["learn"] = metadata["learn"]
        # Likewise a value that is none of the settings.
        if ANSWER_CONTEXT_KEY in metadata:
            task_context[ANSWER_CONTEXT_KEY] = metadata[ANSWER_CONTEXT_KEY]

        task_id = context.task_id or ""
        context_id = context.context_id or ""

        with request_trace_context(metadata):
            # Check if agent supports streaming and client requested it
            try:
                await self._dispatcher.refresh_agent_registry()
            except AgentRegistryUnavailableError as e:
                logger.error(f"A2A dispatch failed for agent '{agent_name}': {e}")
                await self._emit_final(
                    event_queue,
                    task_id,
                    context_id,
                    TaskState.failed,
                    _failure_text(agent_name, e),
                )
                return
            agent_entry = self._dispatcher._registry.get_agent(agent_name)
            capabilities = set(agent_entry.capabilities) if agent_entry else set()
            use_streaming = stream and bool(capabilities & _STREAMING_CAPABILITIES)

            if use_streaming:
                await self._execute_streaming(
                    agent_name,
                    query,
                    tenant_id,
                    task_id,
                    context_id,
                    event_queue,
                    task_context,
                    top_k,
                )
            else:
                await self._execute_non_streaming(
                    agent_name,
                    query,
                    task_context,
                    top_k,
                    task_id,
                    context_id,
                    event_queue,
                )

    async def _execute_non_streaming(
        self,
        agent_name: str,
        query: str,
        task_context: Dict[str, Any],
        top_k: int,
        task_id: str,
        context_id: str,
        event_queue: EventQueue,
    ) -> None:
        """Dispatch non-streaming and emit a single result event."""
        state = TaskState.input_required
        try:
            result = await self._dispatcher.dispatch(
                agent_name=agent_name,
                query=query,
                context=task_context,
                top_k=top_k,
            )
            _raise_if_error(result, f"Agent '{agent_name}'")
            result_text = json.dumps(result, default=str)
        except Exception as e:
            logger.error(f"A2A dispatch failed for agent '{agent_name}': {e}")
            state = TaskState.failed
            result_text = _failure_text(agent_name, e)

        await self._emit_final(event_queue, task_id, context_id, state, result_text)

    @staticmethod
    async def _emit_final(
        event_queue: EventQueue,
        task_id: str,
        context_id: str,
        state: TaskState,
        result_text: str,
    ) -> None:
        response_message = new_agent_text_message(result_text)
        event = TaskStatusUpdateEvent(
            task_id=task_id,
            context_id=context_id,
            final=True,
            status=TaskStatus(
                state=state,
                message=response_message,
            ),
        )
        await event_queue.enqueue_event(event)

    async def _execute_streaming(
        self,
        agent_name: str,
        query: str,
        tenant_id: str,
        task_id: str,
        context_id: str,
        event_queue: EventQueue,
        task_context: Optional[Dict[str, Any]] = None,
        top_k: int = 10,
    ) -> None:
        """Stream agent results as intermediate A2A events.

        Creates the agent, calls process(stream=True), and maps each
        yielded event dict to a TaskStatusUpdateEvent on the A2A queue.
        """
        try:
            async with contextlib.aclosing(
                stream_agent_events(
                    self._dispatcher,
                    agent_name,
                    query,
                    tenant_id,
                    task_context,
                    context_id or task_id,
                    top_k,
                )
            ) as events:
                async for event in events:
                    event_type = event.get("type", "")
                    # An error event is terminal: the dispatch name replaces the
                    # class name the base layer recorded, and final=True closes
                    # the SSE stream with the failure instead of dangling until
                    # the queue tears down.
                    if event_type == "error":
                        event["agent"] = agent_name
                    elif event_type == "final":
                        _raise_if_error(event.get("data", {}), f"Agent '{agent_name}'")
                    event_text = json.dumps(event, default=str)

                    is_final = event_type in ("final", "error")
                    state = (
                        TaskState.failed
                        if event_type == "error"
                        else TaskState.input_required
                        if is_final
                        else TaskState.working
                    )

                    a2a_event = TaskStatusUpdateEvent(
                        task_id=task_id,
                        context_id=context_id,
                        final=is_final,
                        status=TaskStatus(
                            state=state,
                            message=new_agent_text_message(event_text),
                        ),
                    )
                    await event_queue.enqueue_event(a2a_event)
                    if is_final:
                        return

        except Exception as e:
            logger.error(
                f"A2A streaming failed for agent '{agent_name}': {_unwrap_exc(e)}",
                exc_info=True,
            )
            leaves = leaf_exceptions(e)
            leaf_names: list = []
            for leaf in leaves:
                if type(leaf).__name__ not in leaf_names:
                    leaf_names.append(type(leaf).__name__)
            error_text = json.dumps(
                {
                    "type": "error",
                    "agent": agent_name,
                    "error_type": type(leaves[0]).__name__,
                    "message": (
                        f"Agent '{agent_name}' streaming failed with "
                        f"{'; '.join(leaf_names)}. See runtime logs for detail."
                    ),
                }
            )
            error_event = TaskStatusUpdateEvent(
                task_id=task_id,
                context_id=context_id,
                final=True,
                status=TaskStatus(
                    state=TaskState.failed,
                    message=new_agent_text_message(error_text),
                ),
            )
            await event_queue.enqueue_event(error_event)

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        from a2a.types import TaskState, TaskStatus, TaskStatusUpdateEvent

        # task_id/context_id/final are REQUIRED by TaskStatusUpdateEvent; omitting
        # them raises ValidationError on every cancel (the same defect already
        # fixed for the working/terminal events above).
        cancel_event = TaskStatusUpdateEvent(
            task_id=context.task_id or "",
            context_id=context.context_id or "",
            final=True,
            status=TaskStatus(
                state=TaskState.canceled,
                message=new_agent_text_message("Task canceled."),
            ),
        )
        await event_queue.enqueue_event(cancel_event)

    def _infer_agent_from_text(self, text: str) -> str:
        """Fall back to orchestrator_agent when no agent_name is provided.

        The orchestrator plans and executes against the agent registry for
        both simple and complex queries.
        """
        return "orchestrator_agent"

    @staticmethod
    def _client_history(
        context: RequestContext,
    ) -> Optional[List[Dict[str, str]]]:
        """Return a client-supplied conversation history from the message
        metadata, or None if absent/malformed.

        A stateful A2A client (the code REPL) tracks its own turns and sends
        them under ``message.metadata["conversation_history"]``; the server
        otherwise accumulates ``task.history`` itself. Only well-formed
        ``{role, content}`` turns are kept; an empty/absent list returns None so
        the caller falls back to task-derived history.
        """
        message = context.message
        metadata = getattr(message, "metadata", None) if message else None
        if not isinstance(metadata, dict):
            return None
        history = metadata.get("conversation_history")
        if not isinstance(history, list):
            return None
        turns = [
            {"role": turn["role"], "content": turn["content"]}
            for turn in history
            if isinstance(turn, dict) and "role" in turn and "content" in turn
        ]
        return turns or None

    def _extract_conversation_history(
        self, context: RequestContext
    ) -> List[Dict[str, str]]:
        """Extract previous conversation turns from A2A Task.history.

        Returns a list of dicts with 'role' and 'content' keys,
        excluding the current message (which is the latest in history).
        """
        task = context.current_task
        if not task or not task.history:
            return []

        # Task.history includes all messages up to and including the current one.
        # Exclude the last message (the current user input being processed).
        prior_messages: List[Message] = list(task.history[:-1])

        turns: List[Dict[str, str]] = []
        for msg in prior_messages:
            text = get_message_text(msg)
            if text:
                turns.append({"role": msg.role, "content": text})

        return turns
