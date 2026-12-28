"""Plans what a request with several parts still needs after its first search.

The request is searched as typed first. This agent reads what that search
found and names the further searches the request needs, each in one of the
tenant's sources, and whether the person wants the items or a written answer.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import (
    Any,
    Collection,
    Iterable,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import dspy
from pydantic import BaseModel, Field

from cogniverse_agents.memory_aware_mixin import MemoryAwareMixin
from cogniverse_core.agents.a2a_agent import A2AAgent, A2AAgentConfig
from cogniverse_core.agents.base import AgentDeps, AgentInput, AgentOutput
from cogniverse_core.common.router_vocabulary import (
    ROUTER_CRITERIA,
    SEARCH_PLAN_CAPABILITY,
    RouterSource,
)
from cogniverse_foundation.config.lm_deadline import LMCallDeadline
from cogniverse_foundation.config.semantic_router import routed_lm_context_for_async
from cogniverse_foundation.dspy import StructuredJSONAdapter
from cogniverse_foundation.telemetry.config import SPAN_NAME_MISSING_SEARCH
from cogniverse_foundation.telemetry.span_contract import (
    OP_MISSING_SEARCH,
    OP_SEARCH_PLAN,
    PLANNED_SEARCH_PATTERN,
    record_span_io,
)

logger = logging.getLogger(__name__)

SEARCH_PLAN_AGENT = "search_plan_agent"
SEARCH_PLAN_SPAN = "cogniverse.search_plan"

# Further searches one plan may run.
MAX_PLANNED_SEARCHES = 4

# Where what an answer is missing is searched for beside the sources already
# searched: at most this many of the router's best, each of at least this
# probability.
MISSING_SOURCES = 2
MISSING_SOURCE_FLOOR = 0.1

# Characters of an item's text the planner reads.
FOUND_ITEM_TEXT_CHARS = 200

# Characters of past outcomes the planner reads.
PAST_OUTCOMES_CHARS = 1500

# The least closeness to the request (the memory store's score, 1 / (1 +
# distance) between unit vectors) at which a remembered outcome is read.
# On EmbeddingGemma 2 an outcome scores 0.60 to 0.77 for its own request and
# 0.64 to 0.70 for a rewording of it; 99.5% of outcomes of other requests
# score lower than this.
PAST_OUTCOME_MIN_CLOSENESS = 0.58

# What the planner reads as ``found`` when the first search returned no item.
NOTHING_FOUND = "The first search found nothing."

# How a learned plan's statement opens in the planner's memory.
LEARNED_PLAN_PREFIX = "LEARNED PLAN - "

# The name a tenant's memory keeps learned plans under, apart from the
# outcomes of its requests (``SEARCH_PLAN_AGENT``).
LEARNED_PLANS_MEMORY = "search_plan_learned"

# Requests one learned plan names, and the characters of each it keeps.
LEARNED_PLAN_REQUESTS = 3
LEARNED_PLAN_REQUEST_CHARS = 200

Wants = Literal["list", "written"]


class FoundItem(BaseModel):
    """One item a search returned, as the planner reads it."""

    source: str
    title: str = ""
    text: str = ""
    # Every different text the item was found at, when more than one.
    passages: List[str] = Field(default_factory=list)


class PlannedSearch(BaseModel):
    """One further search: the words to search and the source to search."""

    query: str
    source: RouterSource


def searches_for_missing(
    missing: str, searched: List[Tuple[str, str]]
) -> List[PlannedSearch]:
    """``missing``, the query an answer gives for what it lacks, as one
    search of each source in ``searched``, the ``(source, query)`` pairs a
    request has run, in the order the sources were first searched. A source
    already searched for ``missing``, in whatever case and spacing, gets
    none; blank ``missing`` gives none."""
    query = " ".join(missing.split())
    if not query:
        return []
    seen = {(source, " ".join(asked.lower().split())) for source, asked in searched}
    return [
        PlannedSearch(query=query, source=source)
        for source in dict.fromkeys(source for source, _ in searched)
        if (source, query.lower()) not in seen
    ]


def missing_text(written: Mapping[str, Any]) -> str:
    """What the router reads to send a search for what the answer ``written``
    is missing: the answer's sentences, then its ``missing``, so that words
    like "the clip itself" stand beside what they are about."""
    return " ".join(
        [
            *(sentence["text"] for sentence in written.get("sentences") or ()),
            written["missing"],
        ]
    )


def searches_where_sent(
    ranked: Mapping[str, float],
    searches: Sequence[PlannedSearch],
    searched: Iterable[Tuple[str, str]],
) -> List[PlannedSearch]:
    """The searches a round of ``searches`` gains from ``ranked``, the
    router's probability of each source for it, best first: the round's own
    query in each of the ``MISSING_SOURCES`` best that reaches
    ``MISSING_SOURCE_FLOOR`` and that the request has not ``searched``."""
    done = {source for source, _ in searched}
    return [
        PlannedSearch(query=searches[0].query, source=source)
        for source in list(ranked)[:MISSING_SOURCES]
        if ranked[source] >= MISSING_SOURCE_FLOOR and source not in done
    ]


def found_lines(
    found: List[FoundItem], text_chars: int = FOUND_ITEM_TEXT_CHARS
) -> List[str]:
    """``found`` in rank order, one numbered line per item: its source, its
    title and the first ``text_chars`` of its text with whitespace
    collapsed, or of each of its passages, `` ... `` between them."""
    lines = []
    for number, item in enumerate(found, start=1):
        text = " ... ".join(
            cut
            for passage in item.passages or [item.text]
            for cut in (re.sub(r"\s+", " ", passage).strip()[:text_chars],)
            if cut
        )
        title = re.sub(r"\s+", " ", item.title).strip() or "(untitled)"
        lines.append(
            f"[{number}] {item.source}: {title} - {text}"
            if text
            else f"[{number}] {item.source}: {title}"
        )
    return lines


def collection_lines(sources: Tuple[str, ...]) -> str:
    """The tenant's sources, one per line with what each holds."""
    return "\n".join(f"{source} = {ROUTER_CRITERIA[source]}" for source in sources)


class SearchPlanSignature(dspy.Signature):
    """Decide what a request still needs after its first search.

    Read the items the first search found. Add a search only for a part of
    the request those items do not cover, in the collection that holds that
    part, worded the way that collection's content is written. Add no search
    when the found items cover the request. When ``missing`` names what an
    answer written from the items lacked, search for that."""

    # The collections are the same for every plan of a tenant, so they lead
    # the prompt and an engine that keeps what it has read reads them once.
    collections: str = dspy.InputField(
        desc="The collections that can be searched and what each holds"
    )
    request: str = dspy.InputField(desc="What the person asked for")
    found: str = dspy.InputField(
        desc="Items the first search returned, best first; empty when none"
    )
    past_outcomes: str = dspy.InputField(
        desc="How similar requests went before; empty when none"
    )
    missing: str = dspy.InputField(
        desc="What an answer written from the found items lacked; empty when none"
    )
    wants: Wants = dspy.OutputField(
        desc=(
            "list: the person wants the items themselves. written: they want "
            "a comparison, explanation, summary or analysis written from them"
        )
    )
    searches: list[PlannedSearch] = dspy.OutputField(
        desc=(
            f"0 to {MAX_PLANNED_SEARCHES} further searches, each a short query "
            "and one of the listed collections"
        )
    )


class SearchPlanModule(dspy.Module):
    """One LM call under ``StructuredJSONAdapter``, so the engine can only
    answer with a ``wants`` and a list of searches in a known source."""

    def __init__(self) -> None:
        super().__init__()
        self.dspy_adapter = StructuredJSONAdapter()
        self.planner = dspy.Predict(SearchPlanSignature)

    def forward(
        self,
        request: str,
        found: str,
        collections: str,
        past_outcomes: str,
        missing: str,
    ) -> dspy.Prediction:
        with dspy.context(adapter=self.dspy_adapter):
            return self.planner(
                request=request,
                found=found,
                collections=collections,
                past_outcomes=past_outcomes,
                missing=missing,
            )


class SearchPlanInput(AgentInput):
    query: str = Field(..., description="The request as the person typed it")
    tenant_id: str = Field(..., description="Tenant identifier (per-request)")
    found: List[FoundItem] = Field(
        default_factory=list, description="The first search's items, best first"
    )
    sources: List[str] = Field(..., description="The sources the tenant serves")
    searched: List[Tuple[str, str]] = Field(
        default_factory=list,
        description="Each (source, query) already searched for this request",
    )
    past_outcomes: str = Field("", description="Outcomes of similar past requests")
    missing: str = Field(
        "", description="What an answer written from the found items lacked"
    )
    budget_s: Optional[float] = Field(
        None, description="Seconds the plan may take; None: no bound"
    )


class SearchPlanOutput(AgentOutput):
    wants: Wants = Field(..., description="The items, or an answer written from them")
    searches: List[PlannedSearch] = Field(
        default_factory=list, description="Further searches to run, in plan order"
    )
    refused: List[PlannedSearch] = Field(
        default_factory=list,
        description="Planned searches in a source the tenant does not serve",
    )


class SearchPlanDeps(AgentDeps):
    """Dependencies for SearchPlanAgent."""


def kept_searches(
    planned: List[PlannedSearch],
    sources: List[str],
    searched: List[Tuple[str, str]],
) -> Tuple[List[PlannedSearch], List[PlannedSearch]]:
    """``(searches to run, searches refused)`` out of a plan, in plan order.

    A search in a source the tenant does not serve is refused. A search
    without words, one that repeats an earlier one, and one that repeats a
    search already run in that source are left out; the first
    ``MAX_PLANNED_SEARCHES`` of the rest run."""
    seen = {(source, " ".join(query.lower().split())) for source, query in searched}
    kept: List[PlannedSearch] = []
    refused: List[PlannedSearch] = []
    for search in planned:
        query = " ".join(search.query.split())
        if not query:
            continue
        search = PlannedSearch(query=query, source=search.source)
        if search.source not in sources:
            refused.append(search)
            continue
        key = (search.source, query.lower())
        if key in seen:
            continue
        seen.add(key)
        kept.append(search)
    return kept[:MAX_PLANNED_SEARCHES], refused


class PlanReply(BaseModel):
    """A plan as a planner answers it: what the person wants and the further
    searches, each in a known source."""

    wants: Wants
    searches: List[PlannedSearch]


def planned_output(reply: PlanReply, input: SearchPlanInput) -> SearchPlanOutput:
    """The plan ``input``'s request runs out of what its planner answered:
    the searches kept and those refused (``kept_searches``)."""
    kept, refused = kept_searches(list(reply.searches), input.sources, input.searched)
    if refused:
        logger.warning(
            "Search plan for tenant %s named sources it does not serve: %s",
            input.tenant_id,
            [search.source for search in refused],
        )
    return SearchPlanOutput(wants=reply.wants, searches=kept, refused=refused)


def record_plan(
    telemetry_manager: Any, input: SearchPlanInput, output: SearchPlanOutput
) -> None:
    """One ``cogniverse.search_plan`` span carrying what the planner read and
    what it planned."""
    if telemetry_manager is None:
        return
    try:
        with telemetry_manager.span(
            name=SEARCH_PLAN_SPAN, tenant_id=input.tenant_id
        ) as span:
            record_span_io(
                span,
                input_value=input.query,
                output={
                    "found": found_lines(input.found),
                    "sources": list(input.sources),
                    "past_outcomes": input.past_outcomes,
                    "missing": input.missing,
                    **output.model_dump(),
                },
                operation=OP_SEARCH_PLAN,
            )
    except Exception as exc:
        logger.warning(
            "Failed to emit search plan telemetry: tenant=%s error=%s",
            input.tenant_id,
            exc,
        )


def record_missing_search(
    *,
    tenant_id: str,
    request: str,
    found: List[FoundItem],
    missing: str,
    searches: Sequence[Mapping[str, Any]],
    routed: Optional[Mapping[str, float]],
    answer_changed: bool,
) -> None:
    """One ``cogniverse.missing_search`` span for a round of searches made
    with no plan: the items the answer to ``request`` was written from, what
    it was ``missing``, each search made for that (its ``query``, ``source``
    and ``results_count`` or ``degraded``), the router's probability of each
    source for it (``routed``: None when it was not asked, empty when it gave
    no answer), and whether the
    answer's sentences changed. One that cannot be recorded is logged."""
    from cogniverse_foundation.telemetry.manager import get_telemetry_manager

    try:
        with get_telemetry_manager().span(
            name=SPAN_NAME_MISSING_SEARCH, tenant_id=tenant_id
        ) as span:
            record_span_io(
                span,
                input_value=request,
                output={
                    "found": found_lines(found),
                    "missing": missing,
                    "searches": [dict(search) for search in searches],
                    "routed": None if routed is None else dict(routed),
                    "answer_changed": answer_changed,
                },
                operation=OP_MISSING_SEARCH,
            )
    except Exception as exc:
        logger.warning(
            "Failed to emit missing search telemetry: tenant=%s error=%s",
            tenant_id,
            exc,
        )


def learned_plan_statement(
    template: Any, source_of_agent: Mapping[str, str], planners: Collection[str]
) -> str:
    """What the workflow optimizer learned from the planned requests that ran
    one set of steps (a ``WorkflowTemplate``), as the planner's memory holds
    it: the latest ``LEARNED_PLAN_REQUESTS`` of them that completed, the
    collections they searched (the source of each step agent in
    ``source_of_agent``, ``retrieval_agent_sources``), every other step they
    ran but the plan itself (a step of one of ``planners``), the share that
    completed and their mean seconds."""
    agents = [task["agent"] for task in template.task_sequence]
    searched = ", ".join(
        source_of_agent[agent] for agent in agents if agent in source_of_agent
    )
    ran = ", ".join(
        agent
        for agent in agents
        if agent not in source_of_agent and agent not in planners
    )
    steps = " and ".join(
        part
        for part in (searched and f"searched {searched}", ran and f"ran {ran}")
        if part
    )
    requests = "; ".join(
        f"'{' '.join(query.split())[:LEARNED_PLAN_REQUEST_CHARS]}'"
        for query in template.query_patterns[-LEARNED_PLAN_REQUESTS:]
    )
    outcome = ", ".join(
        part
        for part in (
            template.success_rate is not None
            and f"{template.success_rate:.0%} completed",
            template.expected_execution_time is not None
            and f"{template.expected_execution_time:.1f} s on average",
        )
        if part
    )
    return f"{LEARNED_PLAN_PREFIX}Requests like {requests} {steps}: {outcome}."


def remember_learned_plans(
    memory: Any,
    tenant_id: str,
    templates: Iterable[Any],
    source_of_agent: Mapping[str, str],
    planners: Collection[str],
) -> int:
    """Have the memory of ``tenant_id`` hold, under ``LEARNED_PLANS_MEMORY``,
    one statement (``learned_plan_statement``) for each of ``templates`` that
    planned searches produced (``PLANNED_SEARCH_PATTERN``: a planner took a
    step, or what an answer was missing was searched for with no plan), and
    none learned before: a statement it already holds stays, a new one is
    written, and the earlier ones are deleted once every new one is stored.
    ``planners`` are the agents that plan the tenant's searches
    (``planning_agents``). Returns how many statements the templates make.

    ``memory`` is the tenant's ``Mem0MemoryManager``. Raises when it cannot
    be read or written, with every statement it held before still there."""
    statements = list(
        dict.fromkeys(
            learned_plan_statement(template, source_of_agent, planners)
            for template in templates
            if template.pattern == PLANNED_SEARCH_PATTERN
        )
    )
    earlier = memory.get_all_memories(
        tenant_id=tenant_id, agent_name=LEARNED_PLANS_MEMORY, limit=None
    )
    held: dict[str, str] = {}
    for row in earlier:
        held.setdefault(row["memory"], row["id"])
    for statement in statements:
        if statement in held:
            continue
        stored = memory.add_memory(
            content=statement,
            tenant_id=tenant_id,
            agent_name=LEARNED_PLANS_MEMORY,
            infer=False,
        )
        if stored is None:
            raise RuntimeError(
                f"The memory of tenant {tenant_id} did not store a learned plan: "
                f"{statement}"
            )
    kept = {held[statement] for statement in statements if statement in held}
    for row in earlier:
        if row["id"] not in kept:
            memory.delete_memory(row["id"], tenant_id, LEARNED_PLANS_MEMORY)
    return len(statements)


class SearchPlanAgent(
    MemoryAwareMixin, A2AAgent[SearchPlanInput, SearchPlanOutput, SearchPlanDeps]
):
    """Plans the further searches of a request with several parts from what
    its first search found."""

    def __init__(self, deps: SearchPlanDeps) -> None:
        self.plan_module = SearchPlanModule()
        super().__init__(
            deps=deps,
            config=A2AAgentConfig(
                agent_name=SEARCH_PLAN_AGENT,
                agent_description=(
                    "Plans a request's further searches from its first results"
                ),
                capabilities=[SEARCH_PLAN_CAPABILITY],
            ),
            dspy_module=self.plan_module,
        )

    async def _process_impl(self, input: SearchPlanInput) -> SearchPlanOutput:
        routed_lm = await routed_lm_context_for_async(
            self._config_manager, input.tenant_id, SEARCH_PLAN_AGENT
        )
        deadline = (
            None if input.budget_s is None else LMCallDeadline.after(input.budget_s)
        )
        lines = found_lines(input.found)
        with routed_lm:
            prediction = await asyncio.wait_for(
                self.call_dspy(
                    self.plan_module,
                    output_field="searches",
                    deadline=deadline,
                    request=input.query,
                    found="\n".join(lines) or NOTHING_FOUND,
                    collections=collection_lines(tuple(input.sources)),
                    past_outcomes=input.past_outcomes[:PAST_OUTCOMES_CHARS],
                    missing=input.missing,
                ),
                timeout=input.budget_s,
            )
        output = planned_output(
            PlanReply(wants=prediction.wants, searches=list(prediction.searches)),
            input,
        )
        record_plan(self.telemetry_manager, input, output)
        return output

    async def past_outcomes(self, query: str, tenant_id: str) -> str:
        """What the tenant's memory holds about requests like ``query``, as
        one numbered text: the outcomes of its requests at least
        ``PAST_OUTCOME_MIN_CLOSENESS`` close to it, then the learned plans
        nearest it (``LEARNED_PLANS_MEMORY``). Empty when it holds neither.
        Raises when the memory cannot be read."""
        self.set_tenant_for_context(tenant_id)
        outcomes, learned = await asyncio.gather(
            asyncio.to_thread(
                self.relevant_memories, query, min_score=PAST_OUTCOME_MIN_CLOSENESS
            ),
            asyncio.to_thread(
                self.relevant_memories, query, memory_name=LEARNED_PLANS_MEMORY
            ),
        )
        return "\n\n".join(
            f"{i}. {text}" for i, text in enumerate([*outcomes, *learned], 1)
        )

    def remember_plan(
        self,
        query: str,
        tenant_id: str,
        searched: List[Tuple[str, str, int]],
    ) -> None:
        """Record how ``query`` went, in the background: each ``(source,
        query, items found)`` it searched. A request that found nothing is
        recorded as a failure."""
        self.set_tenant_for_context(tenant_id)
        ran = "; ".join(
            f"{source} for '{words}' found {count}" for source, words, count in searched
        )
        if any(count for _, _, count in searched):
            self.write_memory_in_background(self.remember_success, query, ran)
        else:
            self.write_memory_in_background(
                self.remember_failure, query, f"nothing found: {ran}"
            )
