"""A planned request's planner and answer writer served at their own address.

A registered agent that declares ``search_planning`` or ``cited_answer`` and
whose class this runtime does not hold is sent the task the runtime's own
planner or writer reads, as one registered-agent call
(``RegisteredAgentCalls.call``): the request as ``query`` and the rest of the
typed input as ``context``. Its reply is held to the checks the runtime's own
agent's answer is held to and recorded on the same span.
"""

from __future__ import annotations

from typing import Any, Dict, Type, TypeVar

from pydantic import BaseModel, ValidationError

from cogniverse_agents.cited_answer_agent import (
    AnswerReply,
    CitedAnswerInput,
    CitedAnswerOutput,
    checked_answer,
)
from cogniverse_agents.search_plan_agent import (
    PlanReply,
    SearchPlanInput,
    SearchPlanOutput,
    planned_output,
    record_plan,
)
from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_foundation.telemetry.manager import get_telemetry_manager
from cogniverse_runtime.registered_agent_calls import (
    RegisteredAgentCallError,
    RegisteredAgentCalls,
    agent_address,
)

Reply = TypeVar("Reply", bound=BaseModel)


def plan_task(input: SearchPlanInput) -> Dict[str, Any]:
    """The context a planner served elsewhere is sent with the request: the
    tenant, the items found, the sources it may name, the searches already
    run, how similar requests went, what an answer lacked and the seconds
    the plan may take."""
    return input.model_dump(mode="json", exclude={"query"})


def answer_task(input: CitedAnswerInput) -> Dict[str, Any]:
    """The context a writer served elsewhere is sent with the request: the
    tenant, the numbered items, the seconds the answer may take and, when
    the items were found after an answer was written, that answer's
    sentences and what it lacks."""
    return input.model_dump(mode="json", exclude={"query"})


def reply_as(
    agent: AgentEndpoint, schema: Type[Reply], reply: Dict[str, Any], what: str
) -> Reply:
    """``reply`` as the ``schema`` its agent must answer in.

    Raises:
        RegisteredAgentCallError: ``reply`` is outside the schema
            (``reply_outside_schema``), naming the first field that is.
    """
    try:
        return schema.model_validate(reply)
    except ValidationError as outside:
        first = outside.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        raise RegisteredAgentCallError(
            agent.name,
            agent_address(agent),
            "reply_outside_schema",
            f"the {what} is outside its schema: {where}: {first['msg']}",
        ) from outside


class RegisteredPlanner:
    """Plans a request's further searches by asking ``agent``, a planner
    another process serves."""

    def __init__(self, agent: AgentEndpoint, calls: RegisteredAgentCalls) -> None:
        self._agent = agent
        self._calls = calls

    async def process(self, input: SearchPlanInput) -> SearchPlanOutput:
        """The plan ``agent`` answers ``input`` with, its searches kept and
        refused as the runtime's own planner's are (``planned_output``).

        Raises:
            RegisteredAgentCallError: no usable reply, within
                ``input.budget_s`` when it is the shorter bound, or a reply
                outside the plan schema.
        """
        reply = await self._calls.call(
            self._agent, input.query, plan_task(input), within=input.budget_s
        )
        output = planned_output(reply_as(self._agent, PlanReply, reply, "plan"), input)
        record_plan(get_telemetry_manager(), input, output)
        return output


class RegisteredWriter:
    """Writes a request's cited answer by asking ``agent``, a writer another
    process serves."""

    def __init__(self, agent: AgentEndpoint, calls: RegisteredAgentCalls) -> None:
        self._agent = agent
        self._calls = calls

    async def process(self, input: CitedAnswerInput) -> CitedAnswerOutput:
        """The answer ``agent`` writes for ``input``, once it passes the
        citation check the runtime's own writer's answer passes
        (``checked_answer``); each sentence then goes to
        ``input.on_sentence``. For an ``input`` with an answer so far the
        sentences are the ones it adds, and none when it answers that the
        items contradict that answer (``so_far``).

        Raises:
            RegisteredAgentCallError: no usable reply, within
                ``input.budget_s`` when it is the shorter bound, or a reply
                outside the answer schema.
            UncitedAnswerError: the answer fails the citation check.
        """
        reply = await self._calls.call(
            self._agent, input.query, answer_task(input), within=input.budget_s
        )
        output = checked_answer(
            get_telemetry_manager(),
            input,
            reply_as(self._agent, AnswerReply, reply, "answer"),
        )
        if input.on_sentence is not None:
            for sentence in output.sentences:
                input.on_sentence(sentence)
        return output
