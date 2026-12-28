"""The plan of a several-step request's further searches, made from what its
first search found: what the planner reads, what its answer becomes, and what
happens when the LM does not answer."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import replace

import dspy
import pytest
from dspy.utils.exceptions import AdapterParseError, LMTransportError

from cogniverse_agents.search_plan_agent import (
    FOUND_ITEM_TEXT_CHARS,
    LEARNED_PLANS_MEMORY,
    MAX_PLANNED_SEARCHES,
    PAST_OUTCOMES_CHARS,
    SEARCH_PLAN_SPAN,
    FoundItem,
    PlannedSearch,
    SearchPlanAgent,
    SearchPlanDeps,
    SearchPlanInput,
    SearchPlanOutput,
    collection_lines,
    found_lines,
    kept_searches,
    learned_plan_statement,
    missing_text,
    remember_learned_plans,
    searches_for_missing,
    searches_where_sent,
)
from cogniverse_foundation.telemetry.span_contract import (
    OP_SEARCH_PLAN,
    PLANNED_SEARCH_PATTERN,
    TYPED_SEARCH_PATTERN,
)
from cogniverse_sdk.interfaces.workflow_store import WorkflowTemplate
from tests.agents.unit._recording_telemetry import (
    FailingTelemetryManager,
    RecordingTelemetryManager,
)
from tests.utils.recorded_endpoints import RECORDED_REFUSAL, recorded_completion_lm
from tests.utils.shipped_agents import SHIPPED_PLANNERS, SHIPPED_SOURCE_OF_AGENT

QUERY = "compare the snow clips and write up how they differ"
FOUND = [
    FoundItem(
        source="video",
        title="Snow  day\nshovelling",
        text="A man  shovels\nsnow off a driveway   while a plough passes.",
    ),
    FoundItem(source="wiki", title="", text=""),
    FoundItem(source="document", title="Road report", text="x" * 300),
]
FOUND_TEXT = (
    "[1] video: Snow day shovelling - A man shovels snow off a driveway "
    "while a plough passes.\n"
    "[2] wiki: (untitled)\n"
    "[3] document: Road report - " + "x" * FOUND_ITEM_TEXT_CHARS
)
COLLECTIONS_TEXT = (
    "video = Videos: recordings with motion over time, showing actions and "
    "events, often with speech and sound\n"
    "document = Documents: PDFs and scanned pages such as forms, letters, "
    "reports and papers, with text, tables and charts\n"
    "wiki = Wiki: the team's own pages recording decisions, plans and "
    "summaries of its content"
)
SOURCES = ["video", "document", "wiki"]


def _search(query: str, source: str) -> PlannedSearch:
    return PlannedSearch(query=query, source=source)


def _answer(wants: str, *searches: tuple) -> str:
    return json.dumps(
        {
            "wants": wants,
            "searches": [{"query": q, "source": s} for q, s in searches],
        }
    )


def _input(**overrides) -> SearchPlanInput:
    return SearchPlanInput(
        **{
            "query": QUERY,
            "tenant_id": "acme:prod",
            "found": FOUND,
            "sources": SOURCES,
            "searched": [("video", QUERY), ("wiki", QUERY)],
            "past_outcomes": "1. SUCCESS - a snow comparison searched video twice",
            "budget_s": 10.0,
            **overrides,
        }
    )


def _agent(telemetry=None) -> SearchPlanAgent:
    agent = SearchPlanAgent(deps=SearchPlanDeps())
    agent.telemetry_manager = telemetry
    return agent


def test_found_items_are_numbered_lines_with_collapsed_text_cut_to_length():
    assert "\n".join(found_lines(FOUND)) == FOUND_TEXT
    assert found_lines([]) == []


def test_collections_are_the_tenants_sources_with_what_each_holds():
    assert collection_lines(tuple(SOURCES)) == COLLECTIONS_TEXT


class TestKeptSearches:
    def test_a_search_in_a_source_the_tenant_does_not_serve_is_refused(self):
        planned = [_search("plough on a road", "video"), _search("sirens", "audio")]

        assert kept_searches(planned, SOURCES, []) == (
            [_search("plough on a road", "video")],
            [_search("sirens", "audio")],
        )

    def test_repeats_blanks_and_the_first_search_are_left_out(self):
        planned = [
            _search("  Compare the SNOW clips and write up how they differ ", "video"),
            _search(QUERY, "document"),
            _search("plough  on a road", "video"),
            _search("Plough on a road", "video"),
            _search("   ", "wiki"),
        ]

        assert kept_searches(planned, SOURCES, [("video", QUERY)]) == (
            [_search(QUERY, "document"), _search("plough on a road", "video")],
            [],
        )

    def test_the_first_searches_up_to_the_limit_run_in_plan_order(self):
        planned = [_search(f"part {n}", "video") for n in range(6)]

        kept, refused = kept_searches(planned, SOURCES, [])

        assert MAX_PLANNED_SEARCHES == 4
        assert (kept, refused) == (planned[:4], [])


class TestThePlan:
    async def test_the_planner_reads_the_request_the_found_items_and_the_sources(
        self,
    ):
        requests: list = []
        answer = _answer(
            "written", ("snow plough clearing a road", "video"), ("sirens", "audio")
        )
        telemetry = RecordingTelemetryManager()
        with recorded_completion_lm(answer, requests) as lm, dspy.context(lm=lm):
            out = await _agent(telemetry).process(_input())

        assert out == SearchPlanOutput(
            wants="written",
            searches=[_search("snow plough clearing a road", "video")],
            refused=[_search("sirens", "audio")],
        )
        [request] = requests
        system, user = request["messages"]
        assert (system["role"], user["role"]) == ("system", "user")
        assert user["content"] == (
            f"[[ ## collections ## ]]\n{COLLECTIONS_TEXT}\n\n"
            f"[[ ## request ## ]]\n{QUERY}\n\n"
            f"[[ ## found ## ]]\n{FOUND_TEXT}\n\n"
            "[[ ## past_outcomes ## ]]\n"
            "1. SUCCESS - a snow comparison searched video twice\n\n"
            "[[ ## missing ## ]]\n\n\n"
            "Respond with a JSON object in the following order of fields: "
            "`wants` (must be formatted as a valid Python Literal['list', "
            "'written']), then `searches` (must be formatted as a valid Python "
            "list[PlannedSearch])."
        )
        schema = request["response_format"]["json_schema"]["schema"]
        assert schema["required"] == ["wants", "searches"]
        assert schema["properties"]["wants"]["enum"] == ["list", "written"]
        assert schema["$defs"]["PlannedSearch"]["properties"]["source"]["enum"] == [
            "video",
            "image",
            "audio",
            "document",
            "code",
            "wiki",
        ]
        assert [call["name"] for call in telemetry.calls] == [
            "SearchPlanAgent.process",
            SEARCH_PLAN_SPAN,
        ]
        recorded = telemetry.spans[1].attributes
        assert (recorded["input.value"], recorded["operation"]) == (
            QUERY,
            OP_SEARCH_PLAN,
        )
        assert json.loads(recorded["output.value"]) == {
            "found": FOUND_TEXT.split("\n"),
            "sources": SOURCES,
            "past_outcomes": "1. SUCCESS - a snow comparison searched video twice",
            "missing": "",
            "wants": "written",
            "searches": [{"query": "snow plough clearing a road", "source": "video"}],
            "refused": [{"query": "sirens", "source": "audio"}],
        }

    async def test_what_every_plan_of_a_tenant_reads_alike_leads_the_prompt(self):
        """The collections are the same for every plan of a tenant: two plans
        for different requests read the same text up to the request, so an
        engine that keeps what it has read reads it once."""
        requests: list = []
        with recorded_completion_lm(_answer("list"), requests) as lm:
            with dspy.context(lm=lm):
                await _agent().process(_input())
                await _agent().process(
                    _input(query="where is the plough", found=[], past_outcomes="")
                )

        (system, user), (other_system, other_user) = (
            request["messages"] for request in requests
        )
        alike = f"[[ ## collections ## ]]\n{COLLECTIONS_TEXT}\n\n[[ ## request ## ]]\n"
        assert system == other_system
        assert user["content"][: len(alike) + len(QUERY)] == alike + QUERY
        assert other_user["content"].split("\n\n[[ ## found ## ]]")[0] == (
            alike + "where is the plough"
        )

    async def test_a_plan_with_no_further_search_is_an_empty_list(self):
        with recorded_completion_lm(_answer("list")) as lm, dspy.context(lm=lm):
            out = await _agent().process(_input())

        assert out == SearchPlanOutput(wants="list", searches=[], refused=[])

    async def test_past_outcomes_reach_the_planner_cut_to_length(self):
        requests: list = []
        outcomes = "o" * (PAST_OUTCOMES_CHARS + 500)
        with recorded_completion_lm(_answer("list"), requests) as lm:
            with dspy.context(lm=lm):
                await _agent().process(_input(past_outcomes=outcomes, found=[]))

        user = requests[0]["messages"][1]["content"]
        assert (
            "[[ ## found ## ]]\nThe first search found nothing.\n\n"
            f"[[ ## past_outcomes ## ]]\n{'o' * PAST_OUTCOMES_CHARS}\n\n"
            "[[ ## missing ## ]]\n\n\n"
            "Respond with"
        ) in user

    @pytest.mark.expects_telemetry_loss_warning
    async def test_a_plan_span_that_cannot_be_recorded_leaves_the_plan(self, caplog):
        class _PlanSpanFails(RecordingTelemetryManager):
            def span(self, name, tenant_id, start_time=None):
                if name == SEARCH_PLAN_SPAN:
                    return FailingTelemetryManager().span(name, tenant_id)
                return super().span(name, tenant_id, start_time)

        with recorded_completion_lm(_answer("list")) as lm, dspy.context(lm=lm):
            out = await _agent(_PlanSpanFails()).process(_input())

        assert out == SearchPlanOutput(wants="list", searches=[], refused=[])
        assert [
            record.getMessage()
            for record in caplog.records
            if record.name == "cogniverse_agents.search_plan_agent"
        ] == [
            "Failed to emit search plan telemetry: tenant=acme:prod "
            "error=collector unreachable"
        ]


class TestTheLMDoesNotAnswer:
    async def test_an_answer_outside_the_schema_raises(self):
        with recorded_completion_lm(RECORDED_REFUSAL) as lm, dspy.context(lm=lm):
            with pytest.raises(AdapterParseError) as raised:
                await _agent().process(_input())

        assert raised.value.lm_response == RECORDED_REFUSAL

    async def test_a_source_outside_the_vocabulary_raises(self):
        answer = _answer("list", ("the quarterly numbers", "spreadsheet"))
        with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
            with pytest.raises(AdapterParseError) as raised:
                await _agent().process(_input())

        assert "LM response violates the output schema" in str(raised.value)
        assert "spreadsheet" in str(raised.value)

    async def test_an_lm_that_is_down_raises(self):
        lm = dspy.LM(
            model="openai/dead",
            api_base="http://127.0.0.1:9/v1",
            api_key="not-required",
            cache=False,
            num_retries=0,
            timeout=3,
        )
        with dspy.context(lm=lm):
            with pytest.raises(LMTransportError) as raised:
                await _agent().process(_input())

        assert str(raised.value) == (
            "[openai/dead] failed to connect to 127.0.0.1:9: "
            "[Errno 111] Connection refused"
        )

    async def test_an_answer_past_the_budget_raises_at_the_budget(self):
        hold_s = 3.0

        def slow(_request):
            time.sleep(hold_s)
            return _answer("list")

        with recorded_completion_lm(slow) as lm, dspy.context(lm=lm):
            started = time.perf_counter()
            with pytest.raises(asyncio.TimeoutError):
                await _agent().process(_input(budget_s=0.5))
            elapsed = time.perf_counter() - started

        assert 0.5 <= elapsed < hold_s


async def test_concurrent_plans_each_read_their_own_found_items():
    """Eight requests on one agent, all at the LM together: each plan answers
    the request whose found items it was sent."""
    count = 8
    barrier = asyncio.Barrier(count)
    loop = asyncio.get_running_loop()

    def answer(request):
        asyncio.run_coroutine_threadsafe(barrier.wait(), loop).result(timeout=20)
        user = request["messages"][1]["content"]
        number = user.split("[1] video: clip ")[1].split(" ")[0]
        assert f"[[ ## request ## ]]\nrequest {number}\n" in user
        return _answer("list", (f"more about clip {number}", "video"))

    agent = _agent()
    with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
        outs = await asyncio.gather(
            *(
                agent.process(
                    _input(
                        query=f"request {n}",
                        found=[FoundItem(source="video", title=f"clip {n} x")],
                        searched=[],
                    )
                )
                for n in range(count)
            )
        )

    assert outs == [
        SearchPlanOutput(
            wants="list", searches=[_search(f"more about clip {n}", "video")]
        )
        for n in range(count)
    ]


async def test_what_an_answer_lacked_reaches_the_planner_and_no_search_repeats():
    """A second plan reads what the written answer lacked and leaves out every
    search the request already ran, whichever round ran it."""
    requests: list = []
    answer = _answer(
        "written",
        ("snow plough clearing a road", "video"),
        ("road closures in the storm", "document"),
    )
    with recorded_completion_lm(answer, requests) as lm, dspy.context(lm=lm):
        out = await _agent().process(
            _input(
                missing="which roads were closed",
                searched=[
                    ("video", QUERY),
                    ("video", "Snow  plough clearing a ROAD"),
                ],
            )
        )

    assert out == SearchPlanOutput(
        wants="written", searches=[_search("road closures in the storm", "document")]
    )
    assert (
        "[[ ## missing ## ]]\nwhich roads were closed\n\nRespond with"
        in requests[0]["messages"][1]["content"]
    )


def test_an_item_found_at_several_passages_shows_the_start_of_each():
    from cogniverse_agents.search_plan_agent import found_lines

    item = FoundItem(
        source="document",
        title="guide.md",
        text="An  overview.",
        passages=["An  overview.", "", "Scores\nare combined by weight."],
    )

    assert found_lines([item]) == [
        "[1] document: guide.md - An overview. ... Scores are combined by weight."
    ]
    assert found_lines([item], 6) == ["[1] document: guide.md - An ove ... Scores"]
    assert found_lines([FoundItem(source="image", title="a.png", passages=[])]) == [
        "[1] image: a.png"
    ]


def _template(agents, queries, success_rate=2 / 3, seconds=12.34) -> WorkflowTemplate:
    return WorkflowTemplate(
        template_id="workflow-0123456789abcdef",
        name="comparison planned_search workflow",
        description="Workflow learned from checked orchestration outcomes",
        pattern=PLANNED_SEARCH_PATTERN,
        query_patterns=queries,
        task_sequence=[
            {"agent": agent, "task": "process", "dependencies": []} for agent in agents
        ],
        expected_execution_time=seconds,
        success_rate=success_rate,
    )


class TestTheLearnedPlanStatement:
    def test_it_names_the_latest_requests_what_they_searched_and_how_they_went(
        self,
    ):
        template = _template(
            [
                "document_agent",
                "search_agent",
                "wiki_search_agent",
                "search_plan_agent",
                "code_search_agent",
                "cited_answer_agent",
            ],
            [
                "compare the oldest crane notes",
                "compare the crane   notes\nwith the crane code",
                "compare the pier notes with the pier clips",
                "compare the " + "tide " * 60 + "tables",
            ],
        )

        assert learned_plan_statement(
            template, SHIPPED_SOURCE_OF_AGENT, SHIPPED_PLANNERS
        ) == (
            "LEARNED PLAN - Requests like 'compare the crane notes with the crane "
            "code'; 'compare the pier notes with the pier clips'; 'compare the "
            + ("tide " * 60)[:188]
            + "' searched document, video, wiki, code and ran cited_answer_agent: "
            "67% completed, 12.3 s on average."
        )

    @pytest.mark.parametrize(
        "agents, steps",
        [
            (["search_agent", "search_plan_agent"], "searched video"),
            (
                ["search_plan_agent", "deep_synthesis", "detailed_report_agent"],
                "ran deep_synthesis, detailed_report_agent",
            ),
        ],
        ids=["searches only", "no search recorded"],
    )
    def test_it_names_only_the_steps_that_ran(self, agents, steps):
        assert learned_plan_statement(
            _template(agents, ["list the snow clips"], success_rate=1.0, seconds=0.0),
            SHIPPED_SOURCE_OF_AGENT,
            SHIPPED_PLANNERS,
        ) == (
            f"LEARNED PLAN - Requests like 'list the snow clips' {steps}: "
            "100% completed, 0.0 s on average."
        )

    @pytest.mark.parametrize(
        "planners, steps",
        [
            ({"notes_planner"}, "searched document and ran cited_answer_agent"),
            (
                SHIPPED_PLANNERS,
                "searched document and ran notes_planner, cited_answer_agent",
            ),
        ],
        ids=["an agent that plans", "an agent that does not"],
    )
    def test_the_plan_itself_is_the_step_of_an_agent_that_plans(self, planners, steps):
        assert learned_plan_statement(
            _template(
                ["document_agent", "notes_planner", "cited_answer_agent"],
                ["list the snow notes"],
                success_rate=1.0,
                seconds=2.0,
            ),
            SHIPPED_SOURCE_OF_AGENT,
            planners,
        ) == (
            f"LEARNED PLAN - Requests like 'list the snow notes' {steps}: "
            "100% completed, 2.0 s on average."
        )

    @pytest.mark.parametrize(
        "success_rate, seconds, outcome",
        [(None, 4.0, "4.0 s on average"), (0.5, None, "50% completed")],
        ids=["rate unobserved", "seconds unobserved"],
    )
    def test_an_unobserved_measure_is_left_out(self, success_rate, seconds, outcome):
        assert learned_plan_statement(
            _template(
                ["search_agent", "search_plan_agent"],
                ["list the snow clips"],
                success_rate=success_rate,
                seconds=seconds,
            ),
            SHIPPED_SOURCE_OF_AGENT,
            SHIPPED_PLANNERS,
        ) == (
            f"LEARNED PLAN - Requests like 'list the snow clips' searched video: "
            f"{outcome}."
        )


class _PlanMemory:
    """The learned plans a tenant's memory holds, by id."""

    def __init__(self) -> None:
        self.held: dict = {}

    def get_all_memories(self, *, tenant_id, agent_name, limit):
        assert (agent_name, limit) == (LEARNED_PLANS_MEMORY, None)
        return [
            {"id": key, "memory": memory}
            for key, (tenant, memory) in self.held.items()
            if tenant == tenant_id
        ]

    def add_memory(self, *, content, tenant_id, agent_name, infer):
        assert (agent_name, infer) == (LEARNED_PLANS_MEMORY, False)
        key = f"memory-{len(self.held)}"
        self.held[key] = (tenant_id, content)
        return key

    def delete_memory(self, memory_id, tenant_id, agent_name):
        del self.held[memory_id]


class TestWhichWorkflowsAPlanIsLearnedFrom:
    def test_the_pattern_decides_and_not_the_agents_that_took_a_step(self):
        """A second round with no plan teaches as a planned one does; the
        same steps recorded under another pattern, or a generated workflow
        that never ran, teach nothing."""
        steps = ["document_agent", "cited_answer_agent"]
        searched_again = _template(steps, ["what do the crane notes say"], 1.0, 2.0)
        planned = _template(
            ["document_agent", "search_plan_agent"], ["list the crane notes"], 1.0, 3.0
        )
        others = [
            replace(planned, pattern=pattern)
            for pattern in (TYPED_SEARCH_PATTERN, "sequential", None)
        ]
        memory = _PlanMemory()

        assert (
            remember_learned_plans(
                memory,
                "acme:prod",
                [searched_again, planned, *others],
                SHIPPED_SOURCE_OF_AGENT,
                SHIPPED_PLANNERS,
            )
            == 2
        )
        assert list(memory.held.values()) == [
            (
                "acme:prod",
                "LEARNED PLAN - Requests like 'what do the crane notes say' searched "
                "document and ran cited_answer_agent: 100% completed, 2.0 s on "
                "average.",
            ),
            (
                "acme:prod",
                "LEARNED PLAN - Requests like 'list the crane notes' searched "
                "document: 100% completed, 3.0 s on average.",
            ),
        ]


class TestSearchesForWhatAnAnswerIsMissing:
    """``searches_for_missing``: an answer's own query, searched in the
    sources the request has searched."""

    SEARCHED = [
        ("code", "how are spans counted"),
        ("document", "how are spans counted"),
        ("wiki", "how are spans counted"),
        ("code", "span counter"),
    ]

    def test_it_is_searched_once_in_each_source_in_first_searched_order(self):
        assert searches_for_missing(
            "  the span limit of one run \n", self.SEARCHED
        ) == [
            PlannedSearch(query="the span limit of one run", source="code"),
            PlannedSearch(query="the span limit of one run", source="document"),
            PlannedSearch(query="the span limit of one run", source="wiki"),
        ]

    def test_a_source_already_searched_for_it_is_left_out(self):
        assert searches_for_missing("span counter", self.SEARCHED) == [
            PlannedSearch(query="span counter", source="document"),
            PlannedSearch(query="span counter", source="wiki"),
        ]

    def test_a_search_that_differs_only_in_case_and_spacing_is_a_repeat(self):
        assert searches_for_missing("Span  Counter", self.SEARCHED) == [
            PlannedSearch(query="Span Counter", source="document"),
            PlannedSearch(query="Span Counter", source="wiki"),
        ]

    def test_the_request_itself_is_not_searched_again(self):
        assert searches_for_missing("how are spans counted", self.SEARCHED[:3]) == []

    @pytest.mark.parametrize("missing", ["", "   ", "\n\t"])
    def test_a_blank_query_is_no_search(self, missing):
        assert searches_for_missing(missing, self.SEARCHED) == []

    def test_a_request_that_searched_nothing_has_nowhere_to_search(self):
        assert searches_for_missing("the span limit", []) == []


class TestWhereTheRouterSendsWhatIsMissing:
    """``missing_text``, what the router reads, and ``searches_where_sent``,
    the searches its answer adds to a round."""

    ROUND = [
        PlannedSearch(query="the lift itself", source="wiki"),
        PlannedSearch(query="the lift itself", source="audio"),
    ]
    SEARCHED = [("wiki", "show me the lift"), ("audio", "show me the lift")]

    def test_the_router_reads_the_answer_then_what_it_is_missing(self):
        assert (
            missing_text(
                {
                    "sentences": [
                        {"text": "The coach called it a clean and jerk.", "cites": [3]},
                        {"text": "The bar is dropped safely.", "cites": [1]},
                    ],
                    "missing": "the lift itself",
                }
            )
            == "The coach called it a clean and jerk. The bar is dropped safely. "
            "the lift itself"
        )

    @pytest.mark.parametrize("sentences", [[], None])
    def test_an_answer_of_no_sentence_is_read_as_what_it_is_missing(self, sentences):
        assert (
            missing_text({"sentences": sentences, "missing": "the lift itself"})
            == "the lift itself"
        )

    @pytest.mark.parametrize(
        "ranked, sources",
        [
            ({"video": 0.9, "image": 0.06, "wiki": 0.04}, ["video"]),
            ({"audio": 0.79, "video": 0.18, "document": 0.02}, ["video"]),
            ({"video": 0.5, "document": 0.4, "wiki": 0.1}, ["video", "document"]),
            ({"audio": 0.4, "wiki": 0.3, "video": 0.3}, []),
            ({"audio": 0.92, "video": 0.08}, []),
            ({"audio": 0.9, "video": 0.1}, ["video"]),
            ({}, []),
        ],
        ids=[
            "the best",
            "the second",
            "both",
            "a third is left out",
            "below the floor",
            "at the floor",
            "no answer",
        ],
    )
    def test_the_two_best_sources_not_searched_get_the_rounds_own_query(
        self, ranked, sources
    ):
        assert searches_where_sent(ranked, self.ROUND, self.SEARCHED) == [
            PlannedSearch(query="the lift itself", source=source) for source in sources
        ]
