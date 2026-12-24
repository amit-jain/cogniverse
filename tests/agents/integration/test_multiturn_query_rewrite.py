"""
Integration tests for ConversationalQueryRewriteModule with the real served LM.

The module decides whether a query refers back to the conversation
(``refers_to_history``) and resolves the references of one that does; the
dispatcher searches the original query verbatim for every ``self_contained``
decision, and asks the module only about a query ``needs_history_rewrite``
cannot tell is standalone. The fixture holds the 19 self-contained turns of a recorded Search
conversation, each with the exact history the module received — turns the
previous prompt rewrote with content from earlier turns.
"""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import litellm
import pytest

from cogniverse_agents.search_agent import (
    REFERS_BACK,
    SELF_CONTAINED,
    ConversationalQueryRewriteModule,
    SearchAgent,
    SearchOutput,
)
from cogniverse_foundation.config.body_bounded_lm import BodyBoundedLM
from cogniverse_runtime.agent_dispatcher import (
    GROUNDING_SEARCH_TIMEOUT_KEY,
    AgentDispatcher,
)
from tests.agents.integration.conftest import skip_if_no_lm
from tests.utils.memory_store import InMemoryConfigStore

FIXTURE = Path(__file__).parent / "fixtures" / "self_contained_rewrite_turns.json"
SELF_CONTAINED_TURNS = json.loads(FIXTURE.read_text())
WALKTHROUGH_HISTORY = SELF_CONTAINED_TURNS[-1]["conversation_history"]
_SHIPPED_CONFIG = json.loads(
    (Path(__file__).resolve().parents[3] / "configs" / "config.json").read_text()
)
TENANT = "rewrite_org:production"
# The recorded turns the dispatcher returns as asked without an LM call.
STANDALONE_WITHOUT_THE_LM = [
    "What direction did the man look after throwing the disk?",
    "What are the people doing behind the car at the beginning of the video?",
    "man wearing a white lab coat standing in front of a platform and holding",
    "What happens after the biker rides towards the middle of the dirt field?",
    "man performs dives using",
    "What types of diving maneuvers does the man perform in the video?",
]
DECIDED_BY_THE_LM = [
    row for row in SELF_CONTAINED_TURNS if row["query"] not in STANDALONE_WITHOUT_THE_LM
]

pytestmark = pytest.mark.integration


def _turns(history_text: str) -> list[dict]:
    """Split a formatted history back into the turns the dispatcher formats."""
    turns: list[dict] = []
    for line in history_text.split("\n"):
        role, sep, content = line.partition(": ")
        if sep and role in ("user", "assistant", "agent"):
            turns.append({"role": role, "content": content})
        else:
            turns[-1]["content"] += "\n" + line
    return turns


def _dispatcher() -> AgentDispatcher:
    return AgentDispatcher(
        agent_registry=MagicMock(),
        config_manager=MagicMock(),
        schema_loader=MagicMock(),
    )


def _recording_rewriter(dispatcher: AgentDispatcher) -> list:
    """Record every call and prediction of the dispatcher's real rewriter."""
    module = ConversationalQueryRewriteModule()
    dispatcher._query_rewriter = module
    calls: list = []
    real_acall = module.acall

    async def _acall(query, conversation_history):
        prediction = await real_acall(
            query=query, conversation_history=conversation_history
        )
        calls.append((query, conversation_history, prediction))
        return prediction

    module.acall = _acall
    return calls


class TestRecordedConversationFixture:
    def test_fixture_holds_the_recorded_turns(self):
        assert len(SELF_CONTAINED_TURNS) == 19
        assert {frozenset(row) for row in SELF_CONTAINED_TURNS} == {
            frozenset({"query", "conversation_history", "recorded_rewritten_query"})
        }
        assert len({row["query"] for row in SELF_CONTAINED_TURNS}) == 19
        assert [
            row["query"]
            for row in SELF_CONTAINED_TURNS
            if row["recorded_rewritten_query"] != row["query"]
        ] == [
            "What direction did the man look after throwing the disk?",
            "a yellow t",
            "What is the man doing in the video and what is he wearing?",
            "Who is shown standing in front of the platform in the video and what are they holding?",
            "What is the man wearing and what is he doing in the video?",
            "catching",
            "Can you describe the video content in detail?",
            "man performs dives using",
            "What types of diving maneuvers does the man perform in the video?",
        ]


@skip_if_no_lm
class TestQueryRewriteWithRealLLM:
    """Test ConversationalQueryRewriteModule against a real LLM."""

    @pytest.mark.asyncio
    async def test_every_recorded_self_contained_turn_is_searched_verbatim(
        self, dspy_lm
    ):
        """Every recorded turn comes back from the dispatcher unchanged; the
        LM is asked, with the turn's exact history, about all but the clearly
        standalone ones, and decides each is self_contained."""
        dispatcher = _dispatcher()
        calls = _recording_rewriter(dispatcher)

        resolved = await asyncio.gather(
            *(
                dispatcher._rewrite_query_with_history(
                    row["query"], _turns(row["conversation_history"])
                )
                for row in SELF_CONTAINED_TURNS
            )
        )

        for query, _, prediction in calls:
            print(
                f"{query!r}: {prediction.refers_to_history} -> "
                f"{prediction.rewritten_query!r}"
            )
        assert len(DECIDED_BY_THE_LM) == 13
        assert sorted(
            (query, history, prediction.refers_to_history)
            for query, history, prediction in calls
        ) == sorted(
            (row["query"], row["conversation_history"], SELF_CONTAINED)
            for row in DECIDED_BY_THE_LM
        )
        assert resolved == [row["query"] for row in SELF_CONTAINED_TURNS]

    @pytest.mark.parametrize(
        ("query", "history", "referent"),
        [
            (
                "show me more like those",
                "user: search for cat videos\nagent: Found 5 cat video results",
                "cat",
            ),
            (
                "find longer ones",
                "user: search for short cooking tutorials\n"
                "agent: Found 3 short cooking tutorial results",
                "cooking",
            ),
            (
                "show me the recipes from those",
                "user: search for cooking videos\n"
                "agent: Found 8 cooking video results\n"
                "user: filter by Italian cuisine\n"
                "agent: Found 3 Italian cooking videos\n"
                "user: which ones are under 10 minutes\n"
                "agent: Found 2 short Italian cooking videos",
                "italian",
            ),
            ("show me more like that", WALKTHROUGH_HISTORY, "dive"),
            ("longer clips of those", WALKTHROUGH_HISTORY, "dive"),
        ],
        ids=["pronoun", "comparative", "multi_turn", "more_like_that", "those"],
    )
    def test_follow_up_refers_back_and_names_its_referent(
        self, dspy_lm, query, history, referent
    ):
        result = ConversationalQueryRewriteModule()(
            query=query, conversation_history=history
        )

        print(f"{query!r} -> {result.rewritten_query!r}")
        assert result.refers_to_history == REFERS_BACK
        assert referent in result.rewritten_query.lower(), result.rewritten_query

    def test_standalone_query_preserved(self, dspy_lm):
        """A self-contained query is not distorted by unrelated history."""
        result = ConversationalQueryRewriteModule()(
            query="search for dog videos",
            conversation_history="user: find cat photos\nagent: Found 10 cat photos",
        )

        assert result.refers_to_history == SELF_CONTAINED

    @pytest.mark.asyncio
    async def test_dispatcher_rewrite_with_real_llm(self, dspy_lm):
        """The dispatcher resolves 'those' against the history."""
        dispatcher = _dispatcher()
        calls = _recording_rewriter(dispatcher)

        rewritten = await dispatcher._rewrite_query_with_history(
            "show me more like those",
            [
                {"role": "user", "content": "search for cat videos"},
                {"role": "agent", "content": "Found 5 cat video results"},
            ],
        )

        [(_, history, prediction)] = calls
        assert (
            history == "user: search for cat videos\nagent: Found 5 cat video results"
        )
        assert prediction.refers_to_history == REFERS_BACK
        assert rewritten == prediction.rewritten_query.strip()
        assert "cat" in rewritten.lower(), rewritten

    @pytest.mark.asyncio
    async def test_self_contained_query_reaches_search_input_unchanged(self, dspy_lm):
        """With history present, the search the dispatcher runs is handed the
        self-contained query exactly as asked."""
        from cogniverse_foundation.config.manager import ConfigManager

        row = next(r for r in SELF_CONTAINED_TURNS if r["query"] == "catching")
        received = []

        class _RecordingSearchAgent(SearchAgent):
            def __init__(self):
                self.telemetry_manager = None
                self._input_rails = None
                self._output_rails = None

            async def _process_impl(self, input_data):
                received.append(input_data)
                return SearchOutput(
                    query=input_data.query,
                    profile=_SHIPPED_CONFIG["active_video_profile"],
                    search_mode="single_profile",
                )

        store = InMemoryConfigStore()
        store.initialize()
        dispatcher = AgentDispatcher(
            agent_registry=MagicMock(),
            config_manager=ConfigManager(store=store),
            schema_loader=MagicMock(),
        )
        agent = _RecordingSearchAgent()
        dispatcher._get_search_agent = lambda profile, tenant_id: agent
        shipped = {
            "active_video_profile": _SHIPPED_CONFIG["active_video_profile"],
            GROUNDING_SEARCH_TIMEOUT_KEY: _SHIPPED_CONFIG[GROUNDING_SEARCH_TIMEOUT_KEY],
        }

        with patch("cogniverse_foundation.config.utils.get_config") as get_config:
            get_config.return_value = SimpleNamespace(
                get=lambda key, default=None: shipped.get(key, default)
            )
            response = await dispatcher._execute_search_task(
                row["query"],
                TENANT,
                top_k=5,
                conversation_history=_turns(row["conversation_history"]),
            )

        assert [r.query for r in received] == ["catching"]
        assert (response["original_query"], response["rewritten_query"]) == (
            "catching",
            "catching",
        )


@skip_if_no_lm
class TestSharedRewriterUnderConcurrency:
    @pytest.mark.asyncio
    async def test_concurrent_rewrites_each_get_their_own_decision(
        self, dspy_lm, monkeypatch
    ):
        """Four first-touch rewrites on one dispatcher build one module, are
        all in flight on it together, and each returns its own query's answer."""
        built = []
        arrived = []
        all_in_flight = asyncio.Event()
        real_init = ConversationalQueryRewriteModule.__init__

        def _counting_init(self):
            real_init(self)
            built.append(self)
            real_decide = self.decide.acall

            async def _held_decide(**kwargs):
                arrived.append(kwargs["query"])
                if len(arrived) == len(requests):
                    all_in_flight.set()
                await asyncio.wait_for(all_in_flight.wait(), timeout=30)
                return await real_decide(**kwargs)

            self.decide.acall = _held_decide

        monkeypatch.setattr(
            ConversationalQueryRewriteModule, "__init__", _counting_init
        )

        requests = [
            (row["query"], _turns(row["conversation_history"]))
            for row in SELF_CONTAINED_TURNS
            if row["query"] in ("catching", "a yellow t")
        ]
        videos = ["v_-6dz6tBH77I.mp4", "v_J0nA4VgnoCo.mp4"]
        for video in videos:
            requests.append(
                (
                    "Tell me more about the first one",
                    [
                        {"role": "user", "content": "search for sports clips"},
                        {
                            "role": "assistant",
                            "content": (
                                "Found 1 results for 'search for sports clips'\n"
                                f"- {video} (0:05–0:06): An outdoor sports scene."
                            ),
                        },
                    ],
                )
            )

        dispatcher = _dispatcher()
        resolved = await asyncio.gather(
            *(
                dispatcher._rewrite_query_with_history(query, history)
                for query, history in requests
            )
        )

        print(resolved)
        assert [id(module) for module in built] == [id(dispatcher._query_rewriter)]
        assert sorted(arrived) == sorted(query for query, _ in requests)
        assert resolved[:2] == ["a yellow t", "catching"]
        assert [
            [video for video in videos if video.removesuffix(".mp4") in text]
            for text in resolved[2:]
        ] == [[video] for video in videos], resolved


class TestRewriteFaultContract:
    @pytest.mark.asyncio
    async def test_unreachable_lm_raises_for_a_self_contained_query(self):
        """No decision is assumed when the LM cannot be reached: the
        connection error reaches the caller."""
        dispatcher = _dispatcher()
        dispatcher._query_rewriter = ConversationalQueryRewriteModule()
        dispatcher._query_rewriter.set_lm(
            BodyBoundedLM(
                "openai/rewrite-unreachable",
                api_base="http://127.0.0.1:29071/v1",
                api_key="test",
                num_retries=0,
                timeout=1,
                cache=False,
            )
        )
        row = DECIDED_BY_THE_LM[0]
        assert row["query"] == "a yellow t"

        with pytest.raises(litellm.InternalServerError) as refused:
            await dispatcher._rewrite_query_with_history(
                row["query"], _turns(row["conversation_history"])
            )

        assert str(refused.value) == (
            "litellm.InternalServerError: InternalServerError: OpenAIException "
            "- Connection error."
        )
