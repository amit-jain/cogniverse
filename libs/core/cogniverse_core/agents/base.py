"""
Generic Type-Safe Agent Base

Provides the foundation for all agents with compile-time type safety
and runtime Pydantic validation. Type safety is inherent - not an option.

Streaming support: All agents support streaming via `stream=True` parameter.
Call `self.emit_progress()` from within `_process_impl()` to emit progress
events during processing. When streaming, these are yielded to the consumer.
When not streaming, they are silently discarded — zero overhead, zero changes
to agent logic.

Usage:
    class SearchAgent(AgentBase[SearchInput, SearchOutput, SearchDeps]):
        async def _process_impl(self, input: SearchInput) -> SearchOutput:
            self.emit_progress("encoding", "Encoding query...")
            encoded = await self.encode(input.query)

            self.emit_progress("retrieval", "Searching...")
            results = await self.deps.vespa_client.search(encoded)

            return SearchOutput(results=results)

    # Non-streaming — emit_progress calls are no-ops
    result = await agent.process(input)

    # Streaming — emit_progress calls yield SSE events
    async for event in await agent.process(input, stream=True):
        print(event)
        # {"type": "status", "phase": "encoding", "message": "Encoding query..."}
        # {"type": "status", "phase": "retrieval", "message": "Searching..."}
        # {"type": "final", "data": {...}}
"""

import asyncio
import contextlib
import contextvars
import copy
import json
import logging
import threading
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    Callable,
    ClassVar,
    ContextManager,
    Coroutine,
    Dict,
    Generic,
    Iterator,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    Type,
    TypeVar,
    Union,
    get_args,
    overload,
)

if TYPE_CHECKING:
    from cogniverse_core.agents.rails import RailChain
    from cogniverse_foundation.config.lm_deadline import LMCallDeadline

# Dedicated pool for LM round-trips. On the shared default executor (bounded
# small for ordinary offloads), each LM call parks a worker for the full
# request timeout — a burst of slow LM calls occupies every worker and stalls
# all other to_thread users (search, admin, keyframes) runtime-wide. LM calls
# are pure IO waits, so a wide dedicated pool is cheap and confines the blast
# radius to LM traffic.
_LM_EXECUTOR_WORKERS = 64
_LM_EXECUTOR: Optional[ThreadPoolExecutor] = None
_LM_EXECUTOR_LOCK = threading.Lock()


def _lm_executor() -> ThreadPoolExecutor:
    global _LM_EXECUTOR
    if _LM_EXECUTOR is None:
        with _LM_EXECUTOR_LOCK:
            if _LM_EXECUTOR is None:
                _LM_EXECUTOR = ThreadPoolExecutor(
                    max_workers=_LM_EXECUTOR_WORKERS, thread_name_prefix="lm-call"
                )
    return _LM_EXECUTOR


_LM_STREAM_LOOP: Optional[asyncio.AbstractEventLoop] = None


def _lm_stream_loop() -> asyncio.AbstractEventLoop:
    """The event loop DSPy token streams run on.

    DSPy runs a streamed LM call's chunk loop -- the HTTP stream, the
    listener's parsing, the final response assembly -- as coroutines on the
    loop that called ``streamify``. On the serving loop that work stalls every
    other request; here it shares a loop only with other LM streams. One
    long-lived loop keeps the provider's cached async clients on one loop.
    """
    global _LM_STREAM_LOOP
    if _LM_STREAM_LOOP is None:
        with _LM_EXECUTOR_LOCK:
            if _LM_STREAM_LOOP is None:
                loop = asyncio.new_event_loop()
                threading.Thread(
                    target=loop.run_forever, name="lm-stream-loop", daemon=True
                ).start()
                _LM_STREAM_LOOP = loop
    return _LM_STREAM_LOOP


@contextlib.contextmanager
def _abandoned_on_early_exit(deadline: Optional["LMCallDeadline"]):
    """Mark ``deadline`` abandoned when the caller stops waiting early, so an
    LM attempt that has not started never starts."""
    try:
        yield
    except BaseException:
        if deadline is not None:
            deadline.abandon()
        raise


async def _within_deadline(deadline: Optional["LMCallDeadline"], call):
    """Await ``call``, for no longer than ``deadline`` leaves.

    Past the deadline the call is abandoned and its deadline error names the
    endpoint and model of the LM bound for this call.
    """
    if deadline is None:
        return await call
    from cogniverse_foundation.config.lm_deadline import LMCallDeadlineExceeded

    try:
        return await asyncio.wait_for(call, timeout=deadline.remaining_s())
    except LMCallDeadlineExceeded:
        raise
    except TimeoutError:
        import dspy

        lm = dspy.settings.lm
        exceeded = deadline.exceeded(
            endpoint=(getattr(lm, "kwargs", None) or {}).get("api_base"),
            model=str(getattr(lm, "model", None)),
        )
        deadline.abandon()
        raise exceeded from None


async def _call_in_lm_executor(fn, /, *args, **kwargs):
    """``asyncio.to_thread`` semantics on the dedicated LM pool — the
    contextvars snapshot carries the ``dspy.context`` tenant-LM binding into
    the worker thread exactly as ``to_thread`` would."""
    loop = asyncio.get_running_loop()
    ctx = contextvars.copy_context()
    return await loop.run_in_executor(
        _lm_executor(), lambda: ctx.run(fn, *args, **kwargs)
    )


from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cogniverse_core.events.queue import TaskCancelled, publish_phase

logger = logging.getLogger(__name__)

# Per-invocation progress queue for streaming. A dispatcher CACHES agent
# instances and shares one across concurrent requests, so this must NOT be
# instance state (self._progress_queue): a second concurrent stream would
# overwrite the first's queue, cross-wiring their events and leaking the raw
# loop-local sentinel into the wrong stream while the first hangs. A ContextVar
# scopes the queue to each _stream_with_progress invocation (and the
# create_task'd _process_impl that inherits its context), like the memory
# mixin's session/artefact ContextVars.
_PROGRESS_QUEUE: contextvars.ContextVar[Optional[asyncio.Queue]] = (
    contextvars.ContextVar("_agent_progress_queue", default=None)
)
# The agent whose _stream_with_progress set the queue. Token streaming in
# call_dspy is gated on identity: an agent nested inside a streaming agent's
# task (a request's step agent) inherits the queue through the context, and
# without this gate its own LM output would be streamed into the outer answer.
_STREAM_OWNER: contextvars.ContextVar[Optional["AgentBase"]] = contextvars.ContextVar(
    "_agent_stream_owner", default=None
)


@dataclass(frozen=True)
class PromptLines:
    """A ``call_dspy`` input built of lines, sent as the leading lines that fit.

    ``lines`` come most important first; ``head`` and ``tail`` are always
    kept. ``call_dspy`` replaces the value with the text ``fit_lines`` keeps
    for the LM the call is sent to.
    """

    lines: Sequence[str]
    head: Sequence[str] = ()
    tail: Sequence[str] = ()


def _fitted_prompt_lines(
    agent: Any, call_module: Any, inputs: Dict[str, Any]
) -> Dict[str, Any]:
    """``inputs`` with its ``PromptLines`` value, if any, replaced by the text
    that fits the bound LM's allowance for the request ``call_module`` sends.

    The request is rendered by the module's own adapter, else the bound one,
    from the signature and demonstrations of the module's one predictor; a module that calls no
    predictor sends no request, and gets every line.

    Raises:
        ContextWindowUnavailableError: the bound LM knows no allowance.
        PromptBudgetExceededError: the head and tail alone overflow.
        TokenCountUnavailableError: a serving endpoint cannot count.
    """
    import dspy

    from cogniverse_foundation.config.body_bounded_lm import BodyBoundedLM
    from cogniverse_foundation.config.token_budget import (
        ContextWindowUnavailableError,
        fit_lines,
    )

    fields = [name for name, value in inputs.items() if isinstance(value, PromptLines)]
    if not fields:
        return inputs
    if len(fields) > 1:
        raise ValueError(f"only one input is fitted per call, got {fields}")
    [field] = fields
    prompt: PromptLines = inputs[field]
    predictors = call_module.predictors()
    if not predictors:
        # A module that calls no predictor sends no request to fit.
        return {**inputs, field: "\n".join([*prompt.head, *prompt.lines, *prompt.tail])}
    if len(predictors) != 1:
        raise ValueError(
            f"{type(call_module).__name__} calls {len(predictors)} predictors; "
            f"an input is fitted for a module that calls one"
        )
    [predictor] = predictors
    lm = dspy.settings.lm
    adapter = (
        getattr(call_module, "dspy_adapter", None)
        or dspy.settings.adapter
        or dspy.ChatAdapter()
    )

    def render(text: str) -> List[Dict[str, Any]]:
        call_inputs = {**inputs, field: text}
        signature = adapter._call_preprocess(lm, {}, predictor.signature, call_inputs)
        return adapter.format(signature, predictor.demos, call_inputs)

    whole = "\n".join([*prompt.head, *prompt.lines, *prompt.tail])
    allowance = (
        lm.prompt_allowance_for(render(whole))
        if isinstance(lm, BodyBoundedLM)
        else None
    )
    if allowance is None:
        raise ContextWindowUnavailableError(
            f"{getattr(lm, 'model', lm)!r} does not know the context window of "
            f"the endpoints serving it, so the {type(agent).__name__} {field} "
            f"input cannot be fitted"
        )
    fitted = fit_lines(
        list(prompt.lines),
        allowance=allowance,
        render=render,
        head=prompt.head,
        tail=prompt.tail,
    )
    if fitted.kept_lines < fitted.total_lines:
        logger.warning(
            "%s %s keeps %d of %d lines whole and %d characters of the next to "
            "fit the context window of %s: input_tokens=%d",
            type(agent).__name__,
            field,
            fitted.kept_lines,
            fitted.total_lines,
            fitted.cut_chars or 0,
            allowance.budget.model,
            fitted.input_tokens,
        )
    return {**inputs, field: fitted.text}


class _ProgressQueue(asyncio.Queue):
    """A progress queue ``emit_progress`` can feed from any thread.

    ``asyncio.to_thread`` copies the context, so an agent's synchronous step
    run in a worker thread emits into this queue from off the loop; those
    puts are handed to the loop that owns the queue. A put after that loop
    closed has no reader and is dropped.
    """

    def __init__(self) -> None:
        super().__init__()
        self._owner_loop = asyncio.get_running_loop()

    def put_nowait(self, item: Any) -> None:
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self._owner_loop:
            super().put_nowait(item)
            return
        try:
            self._owner_loop.call_soon_threadsafe(super().put_nowait, item)
        except RuntimeError:
            pass


@contextlib.contextmanager
def collect_progress() -> Iterator[asyncio.Queue]:
    """Collect the progress events agents emit in this context.

    Tasks created inside the ``with`` block (and the threads they offload
    to) carry the queue, so an agent run through a non-streaming path
    reports its ``emit_progress`` / ``report_phase`` events to the caller.
    No agent owns the stream, so ``call_dspy`` does not stream tokens.
    """
    queue = _ProgressQueue()
    token = _PROGRESS_QUEUE.set(queue)
    try:
        yield queue
    finally:
        _PROGRESS_QUEUE.reset(token)


def progress_collected() -> bool:
    """Whether anything reads the progress events emitted in this context."""
    return _PROGRESS_QUEUE.get() is not None


def emit_progress_event(
    phase: str, message: str, data: Optional[Dict[str, Any]] = None
) -> None:
    """Hand one progress event to the stream or collector of this context: a
    ``status`` event, or a ``partial`` one carrying ``data``. Without either
    it is dropped."""
    queue = _PROGRESS_QUEUE.get()
    if queue is None:
        return
    event: Dict[str, Any] = {
        "type": "status" if data is None else "partial",
        "phase": phase,
        "message": message,
    }
    if data is not None:
        event["data"] = data
    queue.put_nowait(event)


async def progress_then_result(
    start: Callable[[], Coroutine[Any, Any, Any]], what: str
) -> AsyncGenerator[Tuple[str, Any], None]:
    """Run ``start()`` in a task of its own and yield ``("progress", event)``
    for each progress event emitted in it as it is emitted, then ``("result",
    value)`` with what it returned.

    A failure raises after the events emitted before it. Closing the iterator
    cancels the task and waits for it to unwind; a failure while it does is
    logged as ``what``.
    """
    with collect_progress() as progress:
        running = asyncio.create_task(start())
    next_event: Optional[asyncio.Future] = None
    try:
        while True:
            next_event = asyncio.ensure_future(progress.get())
            await asyncio.wait(
                {next_event, running}, return_when=asyncio.FIRST_COMPLETED
            )
            if not next_event.done():
                break
            yield "progress", next_event.result()
        while not progress.empty():
            yield "progress", progress.get_nowait()
        yield "result", running.result()
    finally:
        if next_event is not None and not next_event.done():
            next_event.cancel()
        if not running.done():
            running.cancel()
            try:
                await running
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception("%s failed while cancelled", what)


def leaf_exceptions(exc: BaseException) -> list[BaseException]:
    """Flatten an ExceptionGroup to its leaf exceptions; a plain exception
    returns itself. ``str()`` on a TaskGroup ExceptionGroup is only the
    wrapper text ("unhandled errors in a TaskGroup"), which hides what
    actually broke."""
    sub = getattr(exc, "exceptions", None)
    if sub:
        return [leaf for e in sub for leaf in leaf_exceptions(e)]
    return [exc]


class ConversationTurn(BaseModel):
    """A single turn in a multi-turn conversation.

    Extracted from A2A Task.history messages for threading through
    the agent pipeline.
    """

    role: str = Field(..., description="Message role: 'user' or 'agent'")
    content: str = Field(..., description="Text content of the message")
    agent_name: Optional[str] = Field(
        default=None, description="Agent that produced this turn (for agent roles)"
    )


class AgentInput(BaseModel):
    """
    Base class for all agent inputs.

    All agent input types must inherit from this.
    Pydantic validation is automatic.
    """

    # Undeclared fields are retained so context an upstream threads through
    # (previous agent results, overlay hints) survives validation.
    model_config = ConfigDict(extra="allow")


class AgentOutput(BaseModel):
    """
    Base class for all agent outputs.

    All agent output types must inherit from this.
    Pydantic validation is automatic.
    """

    model_config = ConfigDict(extra="forbid")


class AgentDeps(BaseModel):
    """
    Base class for agent dependencies.

    Contains configuration, clients, and services the agent needs.
    Agents are tenant-agnostic at startup — tenant_id arrives per-request.
    """

    model_config = ConfigDict(extra="allow")  # Dependencies can have additional fields


# Type variables for generics
InputT = TypeVar("InputT", bound=AgentInput)
OutputT = TypeVar("OutputT", bound=AgentOutput)
DepsT = TypeVar("DepsT", bound=AgentDeps)


class AgentValidationError(Exception):
    """Raised when agent input or output validation fails."""

    def __init__(
        self, message: str, validation_error: Optional[ValidationError] = None
    ):
        super().__init__(message)
        self.validation_error = validation_error


class AgentConfigurationError(Exception):
    """Raised when an agent is constructed without a dependency it requires."""


def require_config_manager(config_manager: Any, *, owner: str) -> Any:
    """Return ``config_manager``, refusing ``None`` at the construction site.

    ``owner`` names the agent the manager is being built for, so the caller
    reads which construction site is missing it.
    """
    if config_manager is None:
        raise AgentConfigurationError(
            f"{owner} requires a config_manager; got None. "
            "Pass config_manager=<ConfigManager> to the constructor; the "
            "runtime injects its own manager."
        )
    return config_manager


class ConfigManagerAware:
    """Holds the injected ConfigManager for an agent.

    ``AgentBase`` and ``MemoryAwareMixin`` both derive from this, so every
    agent — typed A2A agents and the mixin-composed ones alike — reads the
    manager under the single name ``config_manager`` and writes it through
    ``bind_config_manager``.
    """

    # The one storage slot for the injected ConfigManager on any agent.
    _config_manager: Optional[Any] = None

    def bind_config_manager(self, config_manager: Any) -> None:
        """Bind the injected ConfigManager for this agent.

        Called from the agent constructor, and by the runtime for agents it
        builds from ``deps`` alone. ``None`` is a construction bug, not a
        degraded mode: without a manager the agent reads tenant config from the
        process singleton, which points at a different config store than the
        one the caller injected.
        """
        self._config_manager = require_config_manager(
            config_manager, owner=type(self).__name__
        )

    @property
    def config_manager(self) -> Any:
        """The injected ConfigManager.

        Raises:
            AgentConfigurationError: if construction never bound one.
        """
        if self._config_manager is None:
            raise AgentConfigurationError(
                f"{type(self).__name__} has no config_manager bound: it was "
                "constructed without one. Pass config_manager=<ConfigManager> "
                "to the constructor, or call bind_config_manager() at build "
                "time."
            )
        return self._config_manager


# Reserved dispatched-prompt key: the serialized state of the whole compiled
# DSPy module (instructions plus learned demonstrations), written by the
# triggered optimization path and loaded into the per-call module copy.
COMPILED_MODULE_PROMPT_KEY = "__dspy_module__"


def compiled_module_identity(module: Any) -> str:
    """Dotted path of the DSPy module class a compiled state belongs to."""
    cls = type(module)
    return f"{cls.__module__}.{cls.__qualname__}"


def serialize_compiled_module(module: Any) -> str:
    """The published payload for ``module``: its state, class and DSPy version.

    Keys keep the order the module holds them in, so a demonstration whose
    value is an object is served with its fields in the order it was scored.
    """
    import dspy

    return json.dumps(
        {
            "dspy_version": dspy.__version__,
            "module": compiled_module_identity(module),
            "state": module.dump_state(),
        }
    )


def load_compiled_module_state(module: Any, payload: str) -> None:
    """Load a published compiled-module payload into ``module``.

    Raises:
        ValueError: The payload names a different module class, or its state
            cannot be loaded by the running DSPy.
    """
    import dspy

    envelope = json.loads(payload)
    expected = compiled_module_identity(module)
    published = envelope["module"]
    if published != expected:
        raise ValueError(
            f"compiled module state was produced for {published}, not {expected}"
        )
    try:
        module.load_state(envelope["state"])
    except Exception as exc:
        raise ValueError(
            f"compiled module state for {expected} published by dspy "
            f"{envelope['dspy_version']} is not loadable by dspy "
            f"{dspy.__version__}: {type(exc).__name__}: {exc}"
        ) from exc


def _signature_predictor(attr: Any) -> Any:
    """Return the signature-bearing predictor for a module attribute.

    A ``dspy.Predict`` exposes ``.signature`` directly; a
    ``dspy.ChainOfThought`` (and other Predict wrappers) keep the
    underlying ``Predict`` — and thus the signature — on ``.predict``.
    The overlay must reach that inner predictor, otherwise a
    ChainOfThought-based agent (the summarizer) silently
    ignores the dispatched prompt.
    """
    if attr is None:
        return None
    if hasattr(attr, "signature"):
        return attr
    inner = getattr(attr, "predict", None)
    if inner is not None and hasattr(inner, "signature"):
        return inner
    return None


class _DispatchedPromptOverlayContext:
    """Yields the DSPy module to invoke for a single ``call_dspy`` call.

    When a dispatched prompt overlay is in scope (a per-request canary /
    signature-variant selection), ``__enter__`` returns a per-call DEEP
    COPY of the module with the overlay's instructions applied to the
    matching predictors. The shared, dispatcher-cached module is never
    mutated — so a request running concurrently on the same cached
    instance cannot observe another request's (or tenant's) prompt, and
    no restore is needed. When no overlay is in scope (the common case)
    the module is returned unchanged: no copy, no cost.

    The overlay's ``prompts`` is a dict keyed by predictor attribute name
    on the module (e.g. ``"search_optimizer"`` matches
    ``module.search_optimizer``); the value replaces that predictor's
    ``signature.instructions``. Keys that don't match any predictor are
    silently skipped. The reserved key ``COMPILED_MODULE_PROMPT_KEY`` instead
    carries a whole compiled module state — the module class, the publishing
    DSPy version and ``dspy.Module.dump_state`` — and is loaded into the copy,
    so instructions AND learned demonstrations serve exactly as they were
    scored; a state for another module class, an unloadable state or a corrupt
    payload raises rather than serving a half-applied module. The whole thing
    degrades to the base module when the agent exposes no
    ``get_dispatched_prompts`` hook, the getter raises, no prompts are in
    scope, or the clone fails — always preferring the active prompt over a
    crash.
    """

    def __init__(self, agent: Any, module: Any) -> None:
        self._agent = agent
        self._module = module

    def __enter__(self):
        getter = getattr(self._agent, "get_dispatched_prompts", None)
        if not callable(getter):
            return self._module
        try:
            prompts = getter()
        except Exception as exc:  # noqa: BLE001 — defensive
            logger.debug("get_dispatched_prompts raised; ignoring: %s", exc)
            return self._module
        if not isinstance(prompts, dict) or not prompts:
            return self._module

        try:
            local = (
                self._module.deepcopy()
                if hasattr(self._module, "deepcopy")
                else copy.deepcopy(self._module)
            )
        except Exception as exc:  # noqa: BLE001 — defensive
            logger.warning(
                "prompt overlay: module clone failed, serving active prompt: %s",
                exc,
            )
            return self._module

        applied = []
        for name, value in prompts.items():
            if name == COMPILED_MODULE_PROMPT_KEY:
                load_compiled_module_state(local, value)
                applied.append(name)
                continue
            predictor = _signature_predictor(getattr(local, name, None))
            if predictor is None:
                continue
            if not isinstance(value, str) or not value.strip():
                logger.warning(
                    "prompt overlay for %s is not a non-empty string (type=%s); "
                    "serving active prompt for that predictor",
                    name,
                    type(value).__name__,
                )
                continue
            try:
                sig = predictor.signature
                # Newer DSPy returns a new Signature class from
                # with_instructions; fall back to in-place mutation when
                # the helper isn't available. Safe either way — we mutate
                # the clone, never the shared module.
                if hasattr(sig, "with_instructions"):
                    predictor.signature = sig.with_instructions(value)
                else:
                    sig.instructions = value
                applied.append(name)
            except Exception as exc:  # noqa: BLE001 — defensive
                logger.debug("Failed to apply prompt overlay for %s: %s", name, exc)

        if applied:
            logger.debug(
                "Applied dispatched prompt overlay to predictor(s): %s",
                sorted(applied),
            )
        return local

    def __exit__(self, exc_type, exc, tb):
        return False


def _dispatched_prompt_overlay(agent: Any, module: Any):
    """Build the per-call overlay context manager for ``call_dspy``."""
    return _DispatchedPromptOverlayContext(agent, module)


def _register_stream_adapter(listener, adapter) -> None:
    """Teach a StreamListener the field markers of an adapter subclass.

    StreamListener keys support by exact class name and raises on any subclass,
    so both the ambient adapter and the one a module binds for its own call are
    registered under their nearest supported ancestor's spec.
    """
    if adapter is None:
        return
    adapter_name = type(adapter).__name__
    if adapter_name in listener.adapter_identifiers:
        return
    for ancestor in type(adapter).__mro__[1:]:
        spec = listener.adapter_identifiers.get(ancestor.__name__)
        if spec is not None:
            listener.adapter_identifiers[adapter_name] = spec
            return


def _json_string_prefix(raw: str) -> str:
    """Decoded text of the JSON string literal ``raw`` opens, up to the last
    character the stream has completed; empty when ``raw`` opens no string.

    A JSON-adapter StreamListener hands over the field's raw JSON: the opening
    quote, escape sequences, and whatever follows the closing quote. Decoding
    it is what makes the streamed text the value the adapter parses.
    """
    text = raw.lstrip()
    if not text.startswith('"'):
        return ""
    index = 1
    while index < len(text):
        char = text[index]
        if char == "\\":
            width = 6 if text[index + 1 : index + 2] == "u" else 2
            if index + width > len(text):
                break
            index += width
            continue
        if char == '"':
            try:
                return json.loads(text[: index + 1])
            except ValueError:
                return ""
        index += 1
    try:
        decoded = json.loads(text[:index] + '"')
    except ValueError:
        return ""
    if decoded and "\ud800" <= decoded[-1] <= "\udbff":
        decoded = decoded[:-1]
    return decoded


def _rejected_status(leaves: list[BaseException]) -> Optional[int]:
    """The 4xx an LM answered with, when a leaf failure carries one.

    Only a 4xx is a status the LM sent; a connection failure surfaces as a
    synthesized 5xx that no server returned.
    """
    from cogniverse_foundation.config.request_body import http_status_of

    for leaf in leaves:
        status = http_status_of(leaf)
        if status is not None and 400 <= status < 500:
            return status
    return None


def failure_event(name: str, exc: BaseException) -> Dict[str, Any]:
    """The ``error`` event a stream of ``name`` that failed with ``exc`` ends
    on; the failure itself is logged."""
    leaves = leaf_exceptions(exc)
    leaf_names: list = []
    for leaf in leaves:
        if type(leaf).__name__ not in leaf_names:
            leaf_names.append(type(leaf).__name__)
    if isinstance(exc, TaskCancelled):
        # A cancelled workflow stopped where it was told to.
        logger.info("%s stopped at a cancellation: %s", name, exc)
    else:
        logger.error(
            "%s streaming failed with %s",
            name,
            "; ".join(f"{type(le).__name__}: {le}" for le in leaves),
            exc_info=exc,
        )
    # Exception text stays server-side: it can carry credentialed backend
    # URLs. The client gets the leaf type(s), the agent, and the status of a
    # request the LM rejected.
    event = {
        "type": "error",
        "agent": name,
        "error_type": type(leaves[0]).__name__,
    }
    rejected = _rejected_status(leaves)
    status_note = ""
    if rejected is not None:
        event["status"] = rejected
        status_note = f" (LM HTTP {rejected})"
    event["message"] = (
        f"{name} streaming failed with {'; '.join(leaf_names)}{status_note}. "
        "See server logs for detail."
    )
    return event


def _chunk_text(chunk: Any) -> str:
    """The response text one chunk of an LM's stream adds; empty for a chunk
    that carries none (its reasoning, its end, a status)."""
    choices = getattr(chunk, "choices", None)
    return (choices[0].delta.content or "") if choices else ""


def _field_text(raw: str, adapter: Any) -> str:
    """The streamed field's text as ``adapter`` parses it, as far as it goes."""
    import dspy

    if isinstance(adapter, dspy.JSONAdapter):
        return _json_string_prefix(raw)
    return raw.lstrip()


def _require_streamed_output(
    module: Any, adapter: Any, prediction: Any, output_field: str, lm_response: str
) -> None:
    """Refuse a streamed prediction that carries no value for its own field.

    Streaming assembles the prediction from the token stream, so a response
    the adapter could not turn into the field leaves it unset instead of
    raising. That is the same incomplete generation, and it reaches the
    caller as the same error. A blank answer to a field declared with a default
    is an answer, as it is to the adapter.
    """
    from cogniverse_foundation.dspy import LMOutputIncomplete

    value = getattr(prediction, output_field, None)
    if value is not None and (not isinstance(value, str) or value.strip()):
        return
    predictor = next(iter(module.predictors()), None)
    signature = getattr(predictor, "signature", None)
    if signature is None:
        raise ValueError(
            f"Streamed module {type(module).__name__} produced no {output_field} "
            "and declares no signature to name what it should have produced"
        )
    if value is not None and not signature.output_fields[output_field].is_required():
        return
    produced = {
        name: field
        for name, field in prediction.toDict().items()
        if field is not None and (not isinstance(field, str) or field.strip())
    }
    raise LMOutputIncomplete(
        adapter_name=type(adapter).__name__,
        signature=signature,
        lm_response=lm_response,
        missing_fields=(output_field,),
        parsed_result=produced,
    )


class AgentBase(ConfigManagerAware, ABC, Generic[InputT, OutputT, DepsT]):
    """
    Generic type-safe agent base class with streaming support.

    Type safety is inherent - every agent has typed input, output, and dependencies.
    Pydantic validates at runtime; type checkers validate at write-time.

    Streaming: Use `process(input, stream=True)` for SSE-compatible streaming.
    Call `self.emit_progress()` from `_process_impl()` to emit progress events.

    Type Parameters:
        InputT: Agent input type (must extend AgentInput)
        OutputT: Agent output type (must extend AgentOutput)
        DepsT: Agent dependencies type (must extend AgentDeps)

    Example:
        class MyAgent(AgentBase[MyInput, MyOutput, MyDeps]):
            async def _process_impl(self, input: MyInput) -> MyOutput:
                # Full IDE autocomplete, type checking enforced
                return MyOutput(result=input.query.upper())

        # Non-streaming
        result = await agent.process(input)

        # Streaming
        async for event in agent.process(input, stream=True):
            print(event)  # {"type": "final", "data": {...}}
    """

    # Class-level type references extracted from generics
    _input_type: ClassVar[Type[AgentInput]]
    _output_type: ClassVar[Type[AgentOutput]]
    _deps_type: ClassVar[Type[AgentDeps]]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Extract generic type parameters at class definition time."""
        super().__init_subclass__(**kwargs)

        # Walk through the MRO to find our generic parameters
        for base in getattr(cls, "__orig_bases__", []):
            origin = getattr(base, "__origin__", None)
            if origin is AgentBase or (
                origin is not None and issubclass(origin, AgentBase)
            ):
                args = get_args(base)
                if len(args) >= 3:
                    cls._input_type = args[0]
                    cls._output_type = args[1]
                    cls._deps_type = args[2]
                    return

        # If we're a concrete class (not abstract), we need types
        if not getattr(cls, "__abstractmethods__", set()):
            # Check if types were inherited from parent
            if not hasattr(cls, "_input_type"):
                raise TypeError(
                    f"{cls.__name__} must specify generic type parameters: "
                    f"class {cls.__name__}(AgentBase[InputT, OutputT, DepsT])"
                )

    def __init__(self, deps: DepsT) -> None:
        """
        Initialize agent with typed dependencies.

        Args:
            deps: Agent dependencies (validated by Pydantic)

        Raises:
            TypeError: If deps is not the correct type
            ValidationError: If deps fails Pydantic validation
        """
        if not isinstance(deps, self._deps_type):
            raise TypeError(
                f"deps must be {self._deps_type.__name__}, got {type(deps).__name__}"
            )

        self.deps = deps
        self._process_count = 0
        self._error_count = 0
        self._input_rails: Optional["RailChain"] = None
        self._output_rails: Optional["RailChain"] = None

        # Telemetry: auto-initialized from deps.telemetry_config if present.
        # Subclasses may set self.telemetry_manager before calling
        # super().__init__(); in that case we leave it alone.
        if not hasattr(self, "telemetry_manager"):
            self.telemetry_manager: Optional[Any] = None
            self._auto_init_telemetry_manager()

        logger.debug(f"Initialized {self.__class__.__name__}")

    def _auto_init_telemetry_manager(self) -> None:
        """Lazily build a TelemetryManager from ``deps.telemetry_config``.

        Most agents do not need to know anything about telemetry plumbing —
        they just declare ``telemetry_config`` in their deps (or inherit it)
        and AgentBase wires the manager. If telemetry is disabled, missing,
        or fails to initialize, this is a no-op and ``telemetry_manager``
        stays ``None`` so the wrap in ``process()`` falls back to nullcontext.
        """
        config = getattr(self.deps, "telemetry_config", None)
        if config is None or not getattr(config, "enabled", False):
            return
        try:
            from cogniverse_foundation.telemetry.manager import TelemetryManager

            self.telemetry_manager = TelemetryManager(config=config)
        except Exception as exc:
            logger.warning(
                "AgentBase failed to initialize telemetry_manager from deps: %s",
                exc,
            )
            self.telemetry_manager = None

    def set_telemetry_manager(self, telemetry_manager: Any) -> None:
        """Inject a telemetry manager. Overrides any auto-init from deps.

        Use this when the runtime constructs the manager outside the agent
        (e.g., a shared instance owned by the dispatcher) and wants to attach
        it to an existing agent instance.
        """
        self.telemetry_manager = telemetry_manager

    def process_span(self, typed_input: Any) -> ContextManager[Any]:
        """Return a context manager that wraps ``_process_impl`` in a span.

        A caller that runs an agent's work through another of its methods
        (the summarizer's ``summarize``) wraps that call in it, so the run is
        traced under the same span as ``process``.

        Span name is ``f"{ClassName}.process"`` so QualityMonitor and other
        consumers can look up an agent's processing span by class name. The
        ``tenant_id`` is pulled from the input model and MUST be present —
        the runtime no longer falls back to a bootstrap tenant for user
        requests. If no telemetry manager is attached, this returns a
        ``nullcontext`` so the wrap is a zero-cost no-op without demanding
        a tenant_id (useful for unit tests that construct bare inputs).
        """
        if self.telemetry_manager is None:
            return nullcontext()
        from cogniverse_core.common.tenant_utils import require_tenant_id

        tenant_id = require_tenant_id(
            getattr(typed_input, "tenant_id", None),
            source=type(typed_input).__name__,
        )
        span_name = f"{self.__class__.__name__}.process"
        return self.telemetry_manager.span(span_name, tenant_id=tenant_id)

    async def _adapter_lm_context(self) -> ContextManager[Any]:
        """Return a context manager binding this agent's active fine-tuned
        adapter LM for the duration of a ``call_dspy`` invocation, or a
        ``nullcontext`` when there is no adapter to apply.

        The base agent never routes to an adapter. Adapter-aware agents (whose
        DSPy call runs on the shared global LM rather than a per-agent one)
        override this to look up their tenant's active adapter off the event
        loop and, if present, return ``dspy.context(lm=<adapter LM>)`` — vLLM
        serves the LoRA by name, so the DSPy call runs against the fine-tuned
        model. A non-overriding agent's call is wrapped in a no-op.
        """
        return nullcontext()

    def set_rails(
        self,
        input_rails: Optional["RailChain"] = None,
        output_rails: Optional["RailChain"] = None,
    ) -> None:
        """Attach input and/or output rail chains to this agent."""
        self._input_rails = input_rails
        self._output_rails = output_rails

    def emit_progress(
        self,
        phase: str,
        message: str,
        data: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Emit a progress event during processing.

        When streaming (process(stream=True)), events are yielded to the consumer.
        When not streaming, this is a no-op — zero overhead.

        Args:
            phase: Processing phase name (e.g., "thinking", "retrieval", "encoding")
            message: Human-readable status message
            data: Optional partial results to include in the event
        """
        emit_progress_event(phase, message, data)

    async def report_phase(
        self, phase: str, message: str, *, check_cancelled: bool = True
    ) -> None:
        """Report a workflow phase boundary.

        Streams the phase to a streaming caller (``emit_progress``) and
        publishes it as a status event on the task event queue bound to this
        request, if one is. With ``check_cancelled`` it then raises
        ``TaskCancelled`` when that task was cancelled, so the workflow stops
        at this boundary.
        """
        self.emit_progress(phase, message)
        await publish_phase(phase, message, check_cancelled=check_cancelled)

    async def call_dspy(
        self,
        module,
        output_field: str = "summary",
        *,
        stream_view: Optional[Callable[[str], str]] = None,
        on_output: Optional[Callable[[str], None]] = None,
        deadline: Optional["LMCallDeadline"] = None,
        **kwargs,
    ):
        """Call a DSPy module, streaming tokens via emit_progress when active.

        When not streaming, calls module(**kwargs) in a worker thread.
        When streaming, wraps with dspy.streamify() to emit token-by-token
        progress events for the specified output_field.

        A ``PromptLines`` input is sent as the leading lines that fit what
        the bound LM's endpoints accept for this request
        (``_fitted_prompt_lines``), rendered and counted off the event loop.

        If a per-request artefact overlay is in scope (set on the agent via
        ``MemoryAwareMixin.set_dispatched_artefact``), its prompts are
        applied to the module's predictors for the duration of THIS call
        only — they're restored before this method returns. That's what
        makes per-tenant canary + variant selection actually shape agent
        behavior end-to-end.

        Streamed tokens concatenate to a prefix of the stripped field value
        the module returns: the listener's raw text is decoded as the bound
        adapter parses it, ``stream_view`` narrows that to the part the
        agent's own post-processing of the field keeps, and whitespace at the
        end waits for the text that follows it.

        Args:
            module: DSPy module (must have forward() method)
            output_field: Name of the output field to stream tokens for
            stream_view: Maps the field text streamed so far to the part that
                is a prefix of the agent's final value for that field
            on_output: Called with the LM's response as far as it has written
                it, each time more of it arrives. The call is streamed for it
                whether or not this agent is streaming, and emits no token
                events
            deadline: When the caller stops waiting. The LM call gets the time
                that is left, no attempt starts after it, and past it this
                raises ``LMCallDeadlineExceeded`` naming the endpoint
            **kwargs: Arguments to pass to the module call

        Returns:
            DSPy Prediction from the module
        """

        from cogniverse_foundation.config.lm_deadline import bound_lm_call_deadline

        adapter_context = await self._adapter_lm_context()
        with (
            adapter_context,
            _dispatched_prompt_overlay(self, module) as call_module,
            bound_lm_call_deadline(deadline),
            _abandoned_on_early_exit(deadline),
        ):
            if any(isinstance(value, PromptLines) for value in kwargs.values()):
                kwargs = await asyncio.to_thread(
                    _fitted_prompt_lines, self, call_module, kwargs
                )
            if on_output is not None or (
                _PROGRESS_QUEUE.get() is not None and _STREAM_OWNER.get() is self
            ):
                import dspy

                listener = dspy.streaming.StreamListener(output_field)
                _register_stream_adapter(listener, dspy.settings.adapter)
                _register_stream_adapter(
                    listener, getattr(call_module, "dspy_adapter", None)
                )
                adapter = (
                    getattr(call_module, "dspy_adapter", None) or dspy.settings.adapter
                )
                serving_loop = asyncio.get_running_loop()
                pieces: asyncio.Queue = asyncio.Queue()

                async def stream_on_lm_loop():
                    # Without a listener the stream is the LM's own chunks.
                    streaming_fn = dspy.streamify(
                        call_module,
                        stream_listeners=[listener] if on_output is None else [],
                        include_final_prediction_in_output_stream=True,
                    )
                    final = None
                    # The listener reads the bound adapter's markers.
                    with dspy.context(adapter=adapter):
                        async for chunk in streaming_fn(**kwargs):
                            if isinstance(chunk, dspy.Prediction):
                                final = chunk
                            elif isinstance(chunk, dspy.streaming.StreamResponse):
                                serving_loop.call_soon_threadsafe(
                                    pieces.put_nowait, chunk.chunk
                                )
                            elif on_output is not None and (text := _chunk_text(chunk)):
                                serving_loop.call_soon_threadsafe(
                                    pieces.put_nowait, text
                                )
                    return final

                raw = ""
                accumulated = ""

                def receive(piece: str) -> None:
                    nonlocal raw, accumulated
                    raw += piece
                    if on_output is not None:
                        on_output(raw)
                        return
                    visible = _field_text(raw, adapter)
                    if stream_view is not None:
                        visible = stream_view(visible)
                    # Answers are served stripped: trailing whitespace waits
                    # for the text that follows it.
                    visible = visible.strip()
                    if len(visible) <= len(accumulated) or not visible.startswith(
                        accumulated
                    ):
                        return
                    delta = visible[len(accumulated) :]
                    accumulated = visible
                    self.emit_progress(
                        "token",
                        delta,
                        data={"accumulated": accumulated, "output_field": output_field},
                    )

                # run_coroutine_threadsafe schedules from this task's context,
                # so the dspy.context LM binding travels with the stream.
                streaming = asyncio.wrap_future(
                    asyncio.run_coroutine_threadsafe(
                        stream_on_lm_loop(), _lm_stream_loop()
                    )
                )
                try:
                    while True:
                        next_piece = asyncio.ensure_future(pieces.get())
                        await asyncio.wait(
                            {next_piece, streaming},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if not next_piece.done():
                            next_piece.cancel()
                            break
                        receive(next_piece.result())
                    while not pieces.empty():
                        receive(pieces.get_nowait())
                    prediction = streaming.result()
                finally:
                    if not streaming.done():
                        streaming.cancel()
                if prediction is None:
                    prediction = await _within_deadline(
                        deadline, _call_in_lm_executor(call_module, **kwargs)
                    )
                _require_streamed_output(
                    call_module, adapter, prediction, output_field, raw
                )
                return prediction
            else:
                # module(...) not module.forward(...): forward bypasses DSPy's
                # __call__ instrumentation (callbacks, usage tracking, history)
                # and warns on every dispatch.
                return await _within_deadline(
                    deadline, _call_in_lm_executor(call_module, **kwargs)
                )

    def validate_input(self, raw_input: Dict[str, Any]) -> InputT:
        """
        Validate raw input dict and convert to typed InputT.

        Args:
            raw_input: Raw dictionary input

        Returns:
            Validated InputT instance

        Raises:
            AgentValidationError: If validation fails
        """
        try:
            return self._input_type.model_validate(raw_input)
        except ValidationError as e:
            raise AgentValidationError(
                f"Input validation failed for {self._input_type.__name__}: {e}",
                validation_error=e,
            )

    def validate_output(self, raw_output: Dict[str, Any]) -> OutputT:
        """
        Validate raw output dict and convert to typed OutputT.

        Args:
            raw_output: Raw dictionary output

        Returns:
            Validated OutputT instance

        Raises:
            AgentValidationError: If validation fails
        """
        try:
            return self._output_type.model_validate(raw_output)
        except ValidationError as e:
            raise AgentValidationError(
                f"Output validation failed for {self._output_type.__name__}: {e}",
                validation_error=e,
            )

    @overload
    async def process(
        self, input: InputT, stream: Literal[False] = False
    ) -> OutputT: ...

    @overload
    async def process(
        self, input: InputT, stream: Literal[True]
    ) -> AsyncGenerator[Dict[str, Any], None]: ...

    async def process(
        self, input: Union[InputT, Dict[str, Any]], stream: bool = False
    ) -> Union[OutputT, AsyncGenerator[Dict[str, Any], None]]:
        """
        Process typed input. Returns result or async generator based on stream param.

        Runs input rails before _process_impl() and output rails after.

        Args:
            input: Input of type InputT or dict (auto-validated to InputT)
            stream: If True, returns async generator yielding events

        Returns:
            If stream=False: Output of type OutputT
            If stream=True: AsyncGenerator yielding event dicts

        Raises:
            RailBlockedError: If input or output violates a rail
        """
        if isinstance(input, dict):
            typed_input = self.validate_input(input)
        else:
            typed_input = input

        if self._input_rails:
            self._input_rails.check(typed_input.model_dump())

        if stream:
            return self._stream_with_progress(typed_input)

        with self.process_span(typed_input):
            result = await self._process_impl(typed_input)

        if self._output_rails:
            self._output_rails.check(result.model_dump())

        return result

    @abstractmethod
    async def _process_impl(self, input: InputT) -> OutputT:
        """Core processing logic. Subclasses must implement this.

        Call self.emit_progress() during processing to emit streaming events.
        When not streaming, emit_progress is a no-op.

        Args:
            input: Validated input of type InputT

        Returns:
            Output of type OutputT
        """
        pass

    async def _stream_with_progress(
        self, input: InputT
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Run _process_impl() while yielding progress events from emit_progress().

        Creates a progress queue, runs _process_impl in a concurrent task,
        and yields events as they arrive. After _process_impl completes,
        yields the final result. On error, yields an error event.

        Agents do NOT override this. They call self.emit_progress() from
        within _process_impl() instead.
        """
        queue: asyncio.Queue = _ProgressQueue()
        _SENTINEL = object()
        # Scope the queue to THIS invocation so emit_progress (called from the
        # create_task'd _process_impl, which inherits this context) targets this
        # request's queue — not a concurrent request's that overwrote a shared
        # instance attribute.
        token = _PROGRESS_QUEUE.set(queue)
        owner_token = _STREAM_OWNER.set(self)

        result_holder: list = []
        error_holder: list = []

        async def _run_impl():
            try:
                with self.process_span(input):
                    result = await self._process_impl(input)
                result_holder.append(result)
            except Exception as e:
                error_holder.append(e)
            finally:
                queue.put_nowait(_SENTINEL)

        task = asyncio.create_task(_run_impl())

        try:
            while True:
                event = await queue.get()
                if event is _SENTINEL:
                    break
                yield event

            if error_holder:
                yield failure_event(type(self).__name__, error_holder[0])
            elif result_holder:
                payload = result_holder[0].model_dump()
                rail_error = None
                if self._output_rails:
                    from cogniverse_core.agents.rails import RailBlockedError

                    try:
                        self._output_rails.check(payload)
                    except RailBlockedError as exc:
                        rail_error = exc
                if rail_error is not None:
                    agent_cls = type(self).__name__
                    error_type = type(rail_error).__name__
                    logger.warning(
                        "%s output blocked by rail %s: %s",
                        agent_cls,
                        rail_error.rail_name,
                        rail_error.reason,
                    )
                    yield {
                        "type": "error",
                        "agent": agent_cls,
                        "error_type": error_type,
                        "message": (
                            f"{agent_cls} streaming failed with {error_type}. "
                            "See server logs for detail."
                        ),
                    }
                else:
                    yield {"type": "final", "data": payload}
        finally:
            _STREAM_OWNER.reset(owner_token)
            _PROGRESS_QUEUE.reset(token)
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

    async def run(
        self, raw_input: Dict[str, Any], stream: bool = False
    ) -> Union[OutputT, AsyncGenerator[Dict[str, Any], None]]:
        """
        Run agent with raw input dict.

        Validates input, processes, and validates output.

        Args:
            raw_input: Raw dictionary input
            stream: If True, returns async generator yielding events

        Returns:
            If stream=False: Validated output of type OutputT
            If stream=True: AsyncGenerator yielding event dicts

        Raises:
            AgentValidationError: If input or output validation fails
        """
        self._process_count += 1

        try:
            validated_input = self.validate_input(raw_input)

            # Delegate to process() so the input + output rails apply uniformly;
            # then add the output-type guarantee run() promises in its docstring.
            if stream:
                return await self.process(validated_input, stream=True)

            output = await self.process(validated_input)

            if not isinstance(output, self._output_type):
                raise TypeError(
                    f"_process_impl() must return {self._output_type.__name__}, "
                    f"got {type(output).__name__}"
                )

            return output

        except Exception:
            self._error_count += 1
            raise

    @classmethod
    def get_input_schema(cls) -> Dict[str, Any]:
        """Get JSON schema for input type."""
        return cls._input_type.model_json_schema()

    @classmethod
    def get_output_schema(cls) -> Dict[str, Any]:
        """Get JSON schema for output type."""
        return cls._output_type.model_json_schema()

    @classmethod
    def get_deps_schema(cls) -> Dict[str, Any]:
        """Get JSON schema for dependencies type."""
        return cls._deps_type.model_json_schema()

    def get_stats(self) -> Dict[str, Any]:
        """Get agent processing statistics."""
        return {
            "agent": self.__class__.__name__,
            "process_count": self._process_count,
            "error_count": self._error_count,
            "success_rate": (
                (self._process_count - self._error_count) / self._process_count
                if self._process_count > 0
                else 1.0
            ),
        }
