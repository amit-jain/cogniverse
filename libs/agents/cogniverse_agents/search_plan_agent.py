"""Plans what a request with several parts still needs after its first search.

The request is searched as typed first. This agent reads what that search
found and names the further searches the request needs, each in one of the
tenant's sources, and whether the person wants the items or a written answer.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import List, Literal, Optional, Tuple

import dspy
from pydantic import BaseModel, Field

from cogniverse_agents.memory_aware_mixin import MemoryAwareMixin
from cogniverse_core.agents.a2a_agent import A2AAgent, A2AAgentConfig
from cogniverse_core.agents.base import AgentDeps, AgentInput, AgentOutput
from cogniverse_core.common.router_vocabulary import ROUTER_CRITERIA, RouterSource
from cogniverse_foundation.config.lm_deadline import LMCallDeadline
from cogniverse_foundation.config.semantic_router import routed_lm_context_for_async
from cogniverse_foundation.dspy import StructuredJSONAdapter
from cogniverse_foundation.telemetry.span_contract import (
    OP_SEARCH_PLAN,
    record_span_io,
)

logger = logging.getLogger(__name__)

SEARCH_PLAN_AGENT = "search_plan_agent"
SEARCH_PLAN_SPAN = "cogniverse.search_plan"

# Further searches one plan may run.
MAX_PLANNED_SEARCHES = 4

# Characters of an item's text the planner reads.
FOUND_ITEM_TEXT_CHARS = 200

# Characters of past outcomes the planner reads.
PAST_OUTCOMES_CHARS = 1500

# What the planner reads as ``found`` when the first search returned no item.
NOTHING_FOUND = "The first search found nothing."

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

    request: str = dspy.InputField(desc="What the person asked for")
    found: str = dspy.InputField(
        desc="Items the first search returned, best first; empty when none"
    )
    collections: str = dspy.InputField(
        desc="The collections that can be searched and what each holds"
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
                capabilities=["search_planning"],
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
        kept, refused = kept_searches(
            list(prediction.searches), input.sources, input.searched
        )
        if refused:
            logger.warning(
                "Search plan for tenant %s named sources it does not serve: %s",
                input.tenant_id,
                [search.source for search in refused],
            )
        output = SearchPlanOutput(
            wants=prediction.wants, searches=kept, refused=refused
        )
        self._record_plan(input, lines, output)
        return output

    async def past_outcomes(self, query: str, tenant_id: str) -> str:
        """What the tenant's memory holds about requests like ``query``;
        empty when it holds nothing. Raises when the memory cannot be read."""
        self.set_tenant_for_context(tenant_id)
        return await asyncio.to_thread(self.get_relevant_context, query) or ""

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

    def _record_plan(
        self, input: SearchPlanInput, lines: List[str], output: SearchPlanOutput
    ) -> None:
        """One ``cogniverse.search_plan`` span carrying what the planner read
        and what it planned."""
        if self.telemetry_manager is None:
            return
        try:
            with self.telemetry_manager.span(
                name=SEARCH_PLAN_SPAN, tenant_id=input.tenant_id
            ) as span:
                record_span_io(
                    span,
                    input_value=input.query,
                    output={
                        "found": lines,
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
