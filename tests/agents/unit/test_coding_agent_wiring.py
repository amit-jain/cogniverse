"""Unit tests for CodingAgent memory/context wiring.

CodingAgent must inherit MemoryAwareMixin (the extended one with strategies)
and its ``_process_impl`` must enrich the task via inject_context_into_prompt
and pass the ENRICHED task to planning — not the raw input. The wiring is
verified by *executing* ``_process_impl`` with the calls spied, not by grepping
the source (which would pass even if the call were dead).
"""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import pytest

from cogniverse_agents import _rlm_promotion
from cogniverse_agents._rlm_promotion import promoted_context
from cogniverse_agents.coding_agent import (
    CodeContext,
    CodingAgent,
    CodingDeps,
    CodingInput,
)
from cogniverse_agents.inference.rlm_inference import RLMResult
from cogniverse_foundation.config.manager import ConfigManager
from tests.utils.memory_store import InMemoryConfigStore


@pytest.mark.unit
@pytest.mark.ci_fast
class TestCodingAgentMemoryWiring:
    def test_inherits_memory_aware_mixin(self):
        """CodingAgent must inherit the EXTENDED MemoryAwareMixin (with
        get_strategies), not the deleted base."""
        from cogniverse_agents.memory_aware_mixin import MemoryAwareMixin

        assert issubclass(CodingAgent, MemoryAwareMixin)
        assert hasattr(MemoryAwareMixin, "get_strategies")

    def test_inherits_rlm_aware_mixin_too(self):
        """Adding the memory mixin must not drop the RLM base (MRO check)."""
        from cogniverse_agents.mixins.rlm_aware_mixin import RLMAwareMixin

        assert issubclass(CodingAgent, RLMAwareMixin)

    @pytest.mark.asyncio
    async def test_process_impl_enriches_task_and_passes_it_to_plan(self):
        """Run _process_impl with the context wiring spied: it must set the
        tenant, call inject_context_into_prompt(task), and pass the ENRICHED
        result — not the raw task — into _plan. Aborts at _plan to stay focused
        on the wiring rather than the downstream code-generation loop.
        """
        agent = object.__new__(CodingAgent)  # bare instance: exercise wiring only
        captured: dict = {}

        agent.set_tenant_for_context = Mock(
            side_effect=lambda t: captured.__setitem__("tenant", t)
        )
        agent.inject_context_into_prompt = Mock(return_value="ENRICHED_TASK")
        agent.emit_progress = Mock()
        agent._search_code_context = AsyncMock(return_value=CodeContext())

        class _StopAfterPlan(Exception):
            pass

        async def _capture_plan(enriched, code_context, language, carried_out_in):
            captured["plan_task"] = enriched
            captured["plan_carried_out_in"] = carried_out_in
            raise _StopAfterPlan

        agent._plan = _capture_plan

        inp = CodingInput(task="write a quicksort", tenant_id="acme:prod")
        with pytest.raises(_StopAfterPlan):
            await agent._process_impl(inp)

        # Tenant set for context; raw task enriched; the ENRICHED task (not the
        # raw one) is what reaches the planner — proving the wiring is live.
        assert captured["tenant"] == "acme:prod"
        agent.inject_context_into_prompt.assert_called_once_with(
            "write a quicksort", "write a quicksort"
        )
        assert captured["plan_task"] == "ENRICHED_TASK"
        assert captured["plan_carried_out_in"] == (
            "one new file that runs alone in an empty sandbox; no existing file "
            "can be changed or imported"
        )


@pytest.mark.unit
@pytest.mark.ci_fast
class TestTheRecursiveReadIsDecidedByTheCodeItReads:
    """A coding step's payload carries every hit with its metadata; the
    recursive read is given only the code context, so that is measured."""

    HEADER = "# lib/ranges.py :: merge\n"

    @pytest.fixture(autouse=True)
    def _shipped_knobs(self, monkeypatch):
        monkeypatch.setattr(_rlm_promotion, "_promotion_enabled", True)
        monkeypatch.setattr(_rlm_promotion, "_promotion_fraction", 0.75)

    def _hit(self, context_chars: int, **beside) -> dict:
        """A hit whose code context is ``context_chars`` characters long."""
        return {
            "metadata": {
                "file_path": "lib/ranges.py",
                "chunk_name": "merge",
                "source_code": "x" * (context_chars - len(self.HEADER)),
                **beside,
            }
        }

    async def _coded(self, monkeypatch, hit: dict, **asked):
        """The output of a task that succeeds at once, and each recursive read
        it made."""

        class Sandboxes:
            @asynccontextmanager
            async def task_session(self, agent_type, tenant_id):
                yield object()

        store = InMemoryConfigStore()
        store.initialize()
        agent = CodingAgent(
            CodingDeps(tenant_id="acme:prod"),
            search_fn=AsyncMock(return_value=[hit]),
            sandbox_manager=Sandboxes(),
            config_manager=ConfigManager(store=store),
        )
        ran = {"stdout": "1\n", "stderr": "", "exit_code": 0}
        for step, returned in {
            "_plan": "merge them",
            "_generate_code": ("print(1)", "one.py"),
            "_execute_in_sandbox": ran,
            "_evaluate_output": (True, "ok"),
        }.items():
            monkeypatch.setattr(agent, step, AsyncMock(return_value=returned))
        read: list = []

        def process_with_rlm(*, query, context, rlm_options, tenant_id):
            read.append((query, context, tenant_id))
            return RLMResult("Read recursively.", 1, 1, 1, 1.0)

        monkeypatch.setattr(agent, "process_with_rlm", process_with_rlm)
        context = promoted_context(
            "coding_agent", "merge ranges", {"search_results": [hit], **asked}
        )
        output = await agent._process_impl(
            CodingInput(
                task="merge ranges", tenant_id="acme:prod", rlm=context.get("rlm")
            )
        )
        return output, read

    @pytest.mark.asyncio
    @pytest.mark.parametrize("chars, reads", [(37_500, 0), (37_501, 1)])
    async def test_it_starts_one_character_past_the_cutoff(
        self, monkeypatch, chars, reads
    ):
        hit = self._hit(chars)

        output, read = await self._coded(monkeypatch, hit)

        text = self.HEADER + hit["metadata"]["source_code"]
        assert len(text) == chars
        assert read == [("merge ranges", text, "acme:prod")] * reads
        assert output.rlm_synthesis == ("Read recursively." if reads else None)
        assert [change["content"] for change in output.code_changes] == ["print(1)"]
        assert output.success is True

    @pytest.mark.asyncio
    async def test_what_a_hit_carries_beside_its_code_does_not_start_it(
        self, monkeypatch
    ):
        hit = self._hit(12_412, embedding="0" * 200_000)

        output, read = await self._coded(monkeypatch, hit)

        assert (read, output.rlm_synthesis, output.rlm_telemetry) == ([], None, None)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "chars, asked, reads",
        [(200, {"enabled": True}, 1), (60_000, {"enabled": False}, 0)],
        ids=["asked for", "refused"],
    )
    async def test_the_callers_own_setting_decides(
        self, monkeypatch, chars, asked, reads
    ):
        hit = self._hit(chars)

        _, read = await self._coded(monkeypatch, hit, rlm=asked)

        text = self.HEADER + hit["metadata"]["source_code"]
        assert read == [("merge ranges", text, "acme:prod")] * reads
