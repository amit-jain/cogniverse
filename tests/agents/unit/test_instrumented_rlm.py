"""Tests for InstrumentedRLM with EventQueue integration.

Tests verify:
- Event emission at iteration boundaries
- Cancellation via CancellationToken
- Backward compatibility (works without event_queue)
- Integration with RLMInference
"""

import asyncio
import threading
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from dspy.primitives import LocalInterpreter

from cogniverse_agents.inference import (
    InstrumentedRLM,
    RLMCancelledError,
    RLMInference,
)
from cogniverse_core.events.types import (
    EventType,
    TaskState,
)
from cogniverse_foundation.config.unified_config import LLMEndpointConfig

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


def _memory_config_manager():
    """The ConfigManager the runtime binds into this agent, over an in-memory store."""
    from cogniverse_foundation.config.manager import ConfigManager
    from tests.utils.memory_store import InMemoryConfigStore

    store = InMemoryConfigStore()
    store.initialize()
    return ConfigManager(store=store)


class TestInstrumentedRLMBasics:
    """Basic tests for InstrumentedRLM initialization."""

    def test_init_without_event_queue(self):
        """InstrumentedRLM works without event_queue."""
        rlm = InstrumentedRLM(
            "context, query -> answer",
            max_iterations=5,
        )
        assert rlm.max_iterations == 5
        assert rlm._event_queue is None
        assert rlm._task_id is None

    def test_init_with_event_queue(self):
        """InstrumentedRLM accepts event_queue parameters."""
        mock_queue = MagicMock()
        rlm = InstrumentedRLM(
            "context, query -> answer",
            max_iterations=5,
            event_queue=mock_queue,
            task_id="task_123",
            tenant_id="tenant_1",
        )
        assert rlm._event_queue is mock_queue
        assert rlm._task_id == "task_123"
        assert rlm._tenant_id == "tenant_1"

    def test_tenant_id_required_when_event_queue_provided(self):
        """tenant_id is required when event_queue is provided (no silent default)."""
        mock_queue = MagicMock()
        with pytest.raises(ValueError, match="tenant_id is required"):
            InstrumentedRLM(
                "context, query -> answer",
                event_queue=mock_queue,
                tenant_id=None,
            )

    def test_tenant_id_optional_without_event_queue(self):
        """tenant_id may remain None when no event_queue is attached."""
        rlm = InstrumentedRLM(
            "context, query -> answer",
            tenant_id=None,
        )
        assert rlm._tenant_id is None


class TestRLMCancelledError:
    """Tests for RLMCancelledError exception."""

    def test_error_message(self):
        """RLMCancelledError has proper message."""
        error = RLMCancelledError("Custom message")
        assert str(error) == "Custom message"
        assert error.reason is None

    def test_error_with_reason(self):
        """RLMCancelledError stores reason."""
        error = RLMCancelledError("Cancelled", reason="User requested")
        assert error.reason == "User requested"


class TestInstrumentedRLMCancellation:
    """Tests for cancellation support."""

    def test_check_cancelled_no_queue(self):
        """_check_cancelled does nothing without event_queue."""
        rlm = InstrumentedRLM("context, query -> answer")
        # Should not raise
        rlm._check_cancelled()

    def test_check_cancelled_not_cancelled(self):
        """_check_cancelled does nothing when not cancelled."""
        mock_queue = MagicMock()
        mock_queue.cancellation_token.is_cancelled = False

        rlm = InstrumentedRLM(
            "context, query -> answer",
            event_queue=mock_queue,
            task_id="task_123",
            tenant_id="test:unit",
        )
        # Should not raise
        rlm._check_cancelled()

    def test_check_cancelled_raises_when_cancelled(self):
        """_check_cancelled raises RLMCancelledError when cancelled."""
        mock_queue = MagicMock()
        mock_queue.cancellation_token.is_cancelled = True
        mock_queue.cancellation_token.reason = "User requested"

        rlm = InstrumentedRLM(
            "context, query -> answer",
            event_queue=mock_queue,
            task_id="task_123",
            tenant_id="test:unit",
        )

        with pytest.raises(RLMCancelledError) as exc_info:
            rlm._check_cancelled()

        assert "User requested" in str(exc_info.value)
        assert exc_info.value.reason == "User requested"


class TestInstrumentedRLMEventEmission:
    """Tests for event emission logic."""

    def test_emit_sync_no_queue(self):
        """Without an event_queue the event is never even built.

        Every event type requires a task id and a tenant id, which exist only
        alongside a queue; building one anyway raises and takes the whole RLM
        call down with it.
        """
        rlm = InstrumentedRLM("context, query -> answer")
        built = []
        rlm._emit_sync(lambda: built.append("event"))
        assert built == []

    def test_emit_sync_no_task_id(self):
        """Without a task_id the event is never even built."""
        mock_queue = MagicMock()
        rlm = InstrumentedRLM(
            "context, query -> answer",
            event_queue=mock_queue,
            task_id=None,
            tenant_id="test:unit",
        )
        built = []
        rlm._emit_sync(lambda: built.append("event"))
        assert built == []
        assert mock_queue.enqueue.call_count == 0

    @pytest.mark.asyncio
    async def test_emit_sync_enqueues_event(self):
        """_emit_sync enqueues event in running loop."""
        mock_queue = AsyncMock()
        mock_event = MagicMock()

        rlm = InstrumentedRLM(
            "context, query -> answer",
            event_queue=mock_queue,
            task_id="task_123",
            tenant_id="tenant_1",
        )

        # Call _emit_sync in an async context
        rlm._emit_sync(lambda: mock_event)

        # Allow the task to complete
        await asyncio.sleep(0.01)

        # Verify enqueue was called
        mock_queue.enqueue.assert_called_once_with(mock_event)


class TestRLMInferenceWithEventQueue:
    """Tests for RLMInference using InstrumentedRLM."""

    def test_init_with_event_queue(self):
        """RLMInference accepts event_queue parameters."""
        mock_queue = MagicMock()
        rlm_inference = RLMInference(
            llm_config=LLMEndpointConfig(model="openai/gpt-4o"),
            max_iterations=5,
            event_queue=mock_queue,
            task_id="task_123",
            tenant_id="tenant_1",
        )
        assert rlm_inference._event_queue is mock_queue
        assert rlm_inference._task_id == "task_123"
        assert rlm_inference._tenant_id == "tenant_1"

    def test_get_rlm_without_event_queue(self):
        """_get_rlm returns a TolerantRLM (not InstrumentedRLM) without event_queue."""
        from cogniverse_agents.inference.tolerant_interpreter import TolerantRLM

        rlm_inference = RLMInference(
            llm_config=LLMEndpointConfig(model="openai/gpt-4o"),
        )

        rlm = rlm_inference._get_rlm()

        # Non-instrumented path uses the tolerant interpreter, not InstrumentedRLM.
        assert isinstance(rlm, TolerantRLM)
        assert not isinstance(rlm, InstrumentedRLM)

    def test_get_rlm_with_event_queue(self):
        """_get_rlm builds the LM via the real ``create_dspy_lm`` seam and wraps
        it in an InstrumentedRLM when an event_queue is attached.

        ``_get_rlm`` builds the LM through ``create_dspy_lm`` (imported into the
        module), never ``dspy.LM`` — so patching ``rlm_inference.dspy`` was inert
        and proved nothing. Patch the seam the code actually calls and assert the
        built LM is retained on the wrapper for the later ``dspy.context(lm=...)``.
        """
        mock_queue = MagicMock()
        rlm_inference = RLMInference(
            llm_config=LLMEndpointConfig(model="openai/gpt-4o"),
            event_queue=mock_queue,
            task_id="task_123",
            tenant_id="tenant_1",
        )

        sentinel_lm = MagicMock(name="dspy_lm")
        with patch(
            "cogniverse_agents.inference.rlm_inference.create_dspy_lm",
            return_value=sentinel_lm,
        ) as mock_create_lm:
            rlm = rlm_inference._get_rlm()

        # The real construction seam was consulted exactly once with this
        # inference's config, and the built LM is retained for execution.
        mock_create_lm.assert_called_once_with(rlm_inference.llm_config)
        assert rlm_inference._lm is sentinel_lm

        assert isinstance(rlm, InstrumentedRLM)
        assert rlm._event_queue is mock_queue
        assert rlm._task_id == "task_123"
        assert rlm._tenant_id == "tenant_1"


class TestRLMAwareMixinWithEventQueue:
    """Tests for RLMAwareMixin with event_queue."""

    def test_get_rlm_creates_new_instance_with_event_queue(self):
        """get_rlm creates new instance when event_queue provided."""
        from cogniverse_agents.mixins.rlm_aware_mixin import RLMAwareMixin

        class TestAgent(RLMAwareMixin):
            pass

        agent = TestAgent()
        agent.bind_config_manager(_memory_config_manager())
        mock_queue = MagicMock()
        llm_config = LLMEndpointConfig(model="openai/gpt-4o")

        # First call without event_queue
        rlm1 = agent.get_rlm(llm_config=llm_config, tenant_id="test_tenant")

        # Second call with event_queue should create new instance
        rlm2 = agent.get_rlm(
            llm_config=llm_config,
            tenant_id="test_tenant",
            event_queue=mock_queue,
            task_id="task_123",
        )

        # Should be different instances
        assert rlm1 is not rlm2
        assert rlm2._event_queue is mock_queue
        assert rlm2._task_id == "task_123"
        assert rlm2._tenant_id == "test_tenant"

    def test_get_rlm_never_takes_the_tenant_from_the_instance(self):
        """A shared agent instance's attribute is not the request's tenant."""
        from cogniverse_agents.mixins.rlm_aware_mixin import RLMAwareMixin

        class TestAgent(RLMAwareMixin):
            tenant_id = "agent_tenant"

        agent = TestAgent()
        agent.bind_config_manager(_memory_config_manager())
        mock_queue = MagicMock()
        llm_config = LLMEndpointConfig(model="openai/gpt-4o")

        with pytest.raises(ValueError) as raised:
            agent.get_rlm(
                llm_config=llm_config,
                tenant_id="",
                event_queue=mock_queue,
                task_id="task_123",
            )

        assert str(raised.value) == (
            "RLM inference requires the request's tenant_id; a shared agent "
            "instance serves every tenant, so the caller passes it per call."
        )


class TestMarkFallback:
    """Tests for the _mark_fallback helper that tags fallback predictions."""

    def test_mark_fallback_sets_attribute(self):
        """_mark_fallback sets was_fallback=True on a Prediction."""
        from dspy.primitives.prediction import Prediction

        from cogniverse_agents.inference.instrumented_rlm import _mark_fallback

        prediction = Prediction(answer="best-effort")
        assert getattr(prediction, "was_fallback", False) is False

        _mark_fallback(prediction)

        assert prediction.was_fallback is True

    def test_mark_fallback_swallows_immutable_target(self):
        """_mark_fallback never raises even if the target rejects attribute writes."""
        from cogniverse_agents.inference.instrumented_rlm import _mark_fallback

        class Frozen:
            __slots__ = ()  # rejects new attributes

        # Must not raise — this is the "best-effort" contract.
        _mark_fallback(Frozen())  # type: ignore[arg-type]

    def test_clean_completion_has_no_fallback_marker(self):
        """A normal Prediction (no _mark_fallback call) reads as not-fallback."""
        from dspy.primitives.prediction import Prediction

        prediction = Prediction(answer="clean")
        assert getattr(prediction, "was_fallback", False) is False


class TestEventTypes:
    """Tests verifying correct event types are used."""

    def test_status_event_has_working_state(self):
        """StatusEvent uses WORKING state for start."""
        from cogniverse_core.events.types import create_status_event

        event = create_status_event(
            task_id="task_123",
            tenant_id="tenant_1",
            state=TaskState.WORKING,
            phase="rlm_start",
        )

        assert event.event_type == EventType.STATUS
        assert event.state == TaskState.WORKING
        assert event.phase == "rlm_start"

    def test_progress_event_has_iteration_info(self):
        """ProgressEvent includes iteration information."""
        from cogniverse_core.events.types import create_progress_event

        event = create_progress_event(
            task_id="task_123",
            tenant_id="tenant_1",
            current=3,
            total=10,
            step="iteration_4",
            details={"iteration": 4},
        )

        assert event.event_type == EventType.PROGRESS
        assert event.current == 3
        assert event.total == 10
        assert event.percentage == 30.0
        assert event.step == "iteration_4"
        assert event.details == {"iteration": 4}


class TestEmitSyncRetainsTask:
    """_emit_sync must retain the fire-and-forget enqueue task so it is not
    GC'd before it runs, and drop it once complete."""

    @pytest.mark.asyncio
    async def test_event_is_delivered_and_task_tracked_then_released(self):
        delivered = []

        class _RecordingQueue:
            async def enqueue(self, event):
                delivered.append(event)

        rlm = InstrumentedRLM(
            "context, query -> answer",
            event_queue=_RecordingQueue(),
            task_id="task_123",
            tenant_id="tenant_1",
        )

        rlm._emit_sync(lambda: {"e": 1})

        # Retained while in flight.
        assert len(rlm._background_tasks) == 1

        await asyncio.gather(*rlm._background_tasks)

        assert delivered == [{"e": 1}]
        # done_callback cleared the reference.
        assert rlm._background_tasks == set()


class _EventLog:
    """An event queue recording what it is given; ``refuse`` names the event
    types it fails to take."""

    def __init__(self, refuse=(), cancelled=False):
        self.loop = asyncio.get_running_loop()
        self.events = []
        self.refuse = refuse
        self.cancellation_token = MagicMock(is_cancelled=cancelled, reason="user_stop")

    async def enqueue(self, event):
        if event.event_type in self.refuse:
            raise ConnectionError("event store down")
        self.events.append(event)


class _RunFailed(RuntimeError):
    pass


def _failing_rlm(queue, task_id="task_123", tenant_id="acme:prod", error="LM down"):
    rlm = InstrumentedRLM(
        "context, query -> answer",
        event_queue=queue,
        task_id=task_id,
        tenant_id=tenant_id,
    )

    def fail(*_args, **_kwargs):
        raise _RunFailed(error)

    rlm._execute_iteration = fail
    return rlm


def _outline(events):
    return [
        (
            event.event_type,
            getattr(event, "phase", None) or getattr(event, "step", None),
        )
        for event in events
        if event.event_type != EventType.ERROR
    ]


class TestFailedRunReportsItself:
    """A run that raises ends its events with an ErrorEvent naming the cause."""

    @pytest.mark.asyncio
    async def test_a_failing_run_emits_its_error_and_raises_it(self):
        queue = _EventLog()

        with pytest.raises(_RunFailed, match="^LM down$"):
            await asyncio.to_thread(
                _failing_rlm(queue).forward,
                interpreter_factory=LocalInterpreter,
                context="text",
                query="q",
            )

        assert _outline(queue.events) == [
            (EventType.STATUS, "rlm_start"),
            (EventType.PROGRESS, "iteration_1"),
        ]
        failure = queue.events[-1]
        assert (
            failure.event_type,
            failure.task_id,
            failure.tenant_id,
            failure.error_type,
            failure.error_message,
        ) == (EventType.ERROR, "task_123", "acme:prod", "_RunFailed", "LM down")

    @pytest.mark.asyncio
    async def test_a_missing_input_is_reported_too(self):
        queue = _EventLog()

        with pytest.raises(ValueError):
            await asyncio.to_thread(
                _failing_rlm(queue).forward,
                interpreter_factory=LocalInterpreter,
                query="q",
            )

        assert [(e.event_type, e.error_type) for e in queue.events] == [
            (EventType.ERROR, "ValueError")
        ]

    @pytest.mark.asyncio
    async def test_an_undeliverable_error_event_leaves_the_failure_itself(self, caplog):
        queue = _EventLog(refuse=(EventType.ERROR,))

        with pytest.raises(_RunFailed, match="^LM down$"):
            await asyncio.to_thread(
                _failing_rlm(queue).forward,
                interpreter_factory=LocalInterpreter,
                context="text",
                query="q",
            )

        assert [event.event_type for event in queue.events] == [
            EventType.STATUS,
            EventType.PROGRESS,
        ]
        assert [
            record.getMessage()
            for record in caplog.records
            if "was not delivered" in record.getMessage()
        ] == [
            "RLM failure event for task task_123 was not delivered: "
            "ConnectionError: event store down"
        ]

    @pytest.mark.asyncio
    async def test_a_cancelled_run_is_not_an_error(self):
        queue = _EventLog(cancelled=True)

        with pytest.raises(RLMCancelledError):
            await asyncio.to_thread(
                _failing_rlm(queue).forward,
                interpreter_factory=LocalInterpreter,
                context="text",
                query="q",
            )

        assert [event.event_type for event in queue.events] == [EventType.STATUS]

    @pytest.mark.asyncio
    async def test_concurrent_failures_each_report_their_own_task(self):
        queues = [_EventLog() for _ in range(8)]
        together = threading.Barrier(8)

        def run(index):
            rlm = _failing_rlm(
                queues[index], f"task_{index}", f"tenant{index}:main", f"down {index}"
            )
            fail = rlm._execute_iteration

            def fail_together(*args, **kwargs):
                together.wait(timeout=30)
                return fail(*args, **kwargs)

            rlm._execute_iteration = fail_together
            rlm.forward(interpreter_factory=LocalInterpreter, context="text", query="q")

        results = await asyncio.gather(
            *(asyncio.to_thread(run, index) for index in range(8)),
            return_exceptions=True,
        )

        assert [str(result) for result in results] == [f"down {i}" for i in range(8)]
        assert [
            [
                (e.task_id, e.tenant_id, e.error_message)
                for e in queue.events
                if e.event_type == EventType.ERROR
            ]
            for queue in queues
        ] == [[(f"task_{i}", f"tenant{i}:main", f"down {i}")] for i in range(8)]
