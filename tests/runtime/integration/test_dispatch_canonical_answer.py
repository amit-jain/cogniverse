"""The dispatch envelope carries the answer every consumer reads.

Built on the real dispatcher (real ConfigManager, real AgentRegistry) the way
``test_dispatch_egress_enforcement`` builds it. The module owns no Vespa: the
agent execution seam is driven with envelopes built from the shipped output
types, and the wiki round-trip runs the real ``WikiManager`` body against a
recording document backend. The LM and the embedding sidecar are the only
boundaries stood in for, and neither is provisioned by this lane; the router
service that checks a written answer against its sources is a real HTTP
server answering in the sidecar's shape, read through the real client.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import pytest

from cogniverse_agents.wiki.wiki_schema import WIKI_ORIGIN_FILED
from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_core.common.models.model_loaders import RemoteGliclassClient
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_foundation.config.text_embedding import DEFAULT_TEXT_EMBEDDING_MODEL
from cogniverse_foundation.config.utils import create_default_config_manager, get_config
from cogniverse_runtime.agent_dispatcher import _SCHEME_PORTS, AgentDispatcher
from cogniverse_runtime.sandbox_http import DEFAULT_LLM_ADDRESS
from tests.core.unit.test_model_loaders import (
    GLICLASS_MODEL,
    _gliclass_answer,
    _serve_sidecar,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.ci_fast,
    pytest.mark.no_shared_vespa,
]

TENANT = "acme:acme"
ANSWER = "The clip shows a cyclist crossing a bridge at dusk."

# Prior turns the dispatch carries; whether a reply is filed does not depend
# on how many there are.
AUTO_FILE_HISTORY = [
    {"role": "user", "content": "find the red bike"},
    {"role": "assistant", "content": "Clip v_001."},
    {"role": "user", "content": "and the bridge"},
    {"role": "assistant", "content": "Clip v_002."},
    {"role": "user", "content": "at dusk"},
    {"role": "assistant", "content": "Clip v_003."},
]


# The items a written answer cites, as the gateway's hits carry them.
CITED_HITS = [
    {
        "source": "document",
        "document_id": "doc-day",
        "metadata": {
            "title": "bridge_day.md",
            "description": "A cyclist crosses the bridge in daylight.",
        },
    },
    {
        "source": "document",
        "document_id": "doc-dusk",
        "metadata": {
            "title": "bridge_dusk.md",
            "description": "The second clip films the same bridge at dusk.",
        },
    },
]
WRITTEN_SENTENCES = [
    {"text": "Both clips show the same bridge.", "cites": [1, 2]},
    {"text": "The second is filmed at dusk.", "cites": [2]},
]
WRITTEN_TEXT = " ".join(sentence["text"] for sentence in WRITTEN_SENTENCES)


def _written(missing: str = "") -> Dict[str, Any]:
    """A written answer citing both of ``CITED_HITS``."""
    return {
        "status": "written",
        "text": WRITTEN_TEXT,
        "sentences": WRITTEN_SENTENCES,
        "sources": [
            {"n": 1, "source": "document", "id": "doc-day", "title": "bridge_day.md"},
            {"n": 2, "source": "document", "id": "doc-dusk", "title": "bridge_dusk.md"},
        ],
        "missing": missing,
    }


@pytest.fixture
def support_service():
    """The router service, calling every sentence supported by its sources;
    ``seen`` records each request's payload."""
    state: Dict[str, Any] = {"seen": []}

    def handler(path, body, authorization):
        payload = json.loads(body)
        state["seen"].append(payload)
        return 200, _gliclass_answer(
            predictions=[
                {"supported": 0.9, "unsupported": 0.1} for _ in payload["queries"]
            ]
        )

    server, url = _serve_sidecar(handler)
    state["client"] = RemoteGliclassClient(url, GLICLASS_MODEL)
    yield state
    server.shutdown()


def _checked_by(dispatcher: AgentDispatcher, support: Dict[str, Any]) -> None:
    """Point the dispatcher's answer check at the test's router service."""
    dispatcher._support_client = lambda: support["client"]


class _StubSandboxManager:
    """Returns a fixed policy per agent, as SandboxManager does."""

    def __init__(self, policies: Dict[str, Dict[str, Any]]):
        self._policies = policies

    def get_policy(self, agent_name: str) -> Optional[Dict[str, Any]]:
        return self._policies.get(agent_name)


class _BrokenConfigManager:
    """A config manager whose system config carries an unparseable address."""

    def __init__(self, system_config: Any):
        self._system_config = system_config

    def get_system_config(self) -> Any:
        return self._system_config


class _RecordingBackend:
    """Records the documents a WikiManager feeds; owns no schema."""

    def __init__(self) -> None:
        self.fed: List[Dict[str, Any]] = []

    def schema_exists(self, base_schema: str, tenant_id: str) -> bool:
        return False

    def get_document_fields(self, *args, **kwargs):
        return None

    def put_document(self, document, **kwargs):
        self.fed.append({"document": document, "kwargs": kwargs})
        return True

    def conditional_put_document(self, document, **kwargs):
        self.fed.append({"document": document, "kwargs": kwargs})
        return True


def _dispatcher(
    policies: Optional[Dict[str, Dict[str, Any]]] = None,
) -> AgentDispatcher:
    config_manager = create_default_config_manager()
    return AgentDispatcher(
        agent_registry=AgentRegistry(tenant_id=TENANT, config_manager=config_manager),
        config_manager=config_manager,
        schema_loader=None,
        sandbox_manager=_StubSandboxManager(policies or {}),
    )


def _register(dispatcher: AgentDispatcher, name: str, capabilities: List[str]) -> None:
    dispatcher._registry.register_agent(
        AgentEndpoint(
            name=name,
            url="http://localhost:8003",
            capabilities=capabilities,
        )
    )


def _summarizer_envelope(query: str = "summarize the clip") -> Dict[str, Any]:
    """The envelope ``_execute_summarization_task`` returns, built from the
    shipped ``SummaryResult``."""
    from cogniverse_agents.summarizer_agent import SummaryResult, ThinkingPhase

    result = SummaryResult(
        summary=ANSWER,
        key_points=["cyclist", "bridge"],
        visual_insights=["dusk light"],
        confidence_score=0.77,
        thinking_phase=ThinkingPhase(
            key_themes=["cycling"],
            content_categories=["video"],
            relevance_scores={"v_001": 0.9},
            visual_elements=["bridge"],
            reasoning="Both clips share the bridge setting.",
        ),
        metadata={"result_count": 2},
    )
    return {
        "status": "success",
        "agent": "summarizer_agent",
        "message": f"Generated summary for '{query}'",
        "result": dataclasses.asdict(result),
    }


async def _drain_background(dispatcher: AgentDispatcher) -> None:
    while dispatcher._background_tasks:
        await asyncio.gather(*list(dispatcher._background_tasks))


class TestCanonicalAnswerOnTheEnvelope:
    async def test_dispatch_stamps_the_answer_text(self):
        dispatcher = _dispatcher()
        _register(dispatcher, "summarizer_agent", ["summarization"])
        envelope = _summarizer_envelope()

        async def execute(query, tenant_id, context=None):
            return dict(envelope)

        dispatcher._execute_summarization_task = execute
        dispatcher._spawn_background = lambda coro: coro.close()

        result = await dispatcher.dispatch(
            "summarizer_agent", "summarize the clip", context={"tenant_id": TENANT}
        )

        assert result["answer"] == ANSWER
        assert set(result) == {"status", "agent", "message", "result", "answer"}
        assert result["message"] == "Generated summary for 'summarize the clip'"
        assert result["result"] == envelope["result"]

    async def test_error_envelope_gets_no_answer_and_is_preserved(self):
        dispatcher = _dispatcher()
        _register(dispatcher, "summarizer_agent", ["summarization"])
        error_envelope = {
            "status": "error",
            "agent": "summarizer_agent",
            "error": "SummarizerError: LM endpoint refused the connection",
        }

        async def execute(query, tenant_id, context=None):
            return dict(error_envelope)

        dispatcher._execute_summarization_task = execute
        dispatcher._spawn_background = lambda coro: coro.close()

        result = await dispatcher.dispatch(
            "summarizer_agent", "summarize the clip", context={"tenant_id": TENANT}
        )

        assert result == error_envelope

    async def test_raising_agent_produces_no_answer(self):
        dispatcher = _dispatcher()
        _register(dispatcher, "summarizer_agent", ["summarization"])
        seen: Dict[str, Any] = {}

        async def execute(query, tenant_id, context=None):
            raise RuntimeError("LM endpoint refused the connection")

        def spawn(coro):
            seen["background"] = True
            coro.close()

        dispatcher._execute_summarization_task = execute
        dispatcher._spawn_background = spawn

        with pytest.raises(RuntimeError) as excinfo:
            await dispatcher.dispatch(
                "summarizer_agent", "summarize the clip", context={"tenant_id": TENANT}
            )

        assert str(excinfo.value) == "LM endpoint refused the connection"
        assert seen == {}


class TestWikiAutoFileReadsTheAnswer:
    async def test_filed_page_body_is_the_written_answer(
        self, monkeypatch, support_service
    ):
        from cogniverse_agents.wiki.wiki_manager import WikiManager
        from cogniverse_runtime.routers import wiki as wiki_router
        from cogniverse_sdk.document import DocumentFieldMapping

        backend = _RecordingBackend()
        manager = WikiManager(
            backend_resolver=lambda: backend,
            tenant_id=TENANT,
            schema_name="wiki_pages_acme_acme",
        )
        # The embedding sidecar is the one boundary this module does not
        # provision; every other step of save_session runs for real.
        monkeypatch.setattr(manager, "_generate_embedding", lambda *a, **k: [0.1] * 768)
        monkeypatch.setattr(wiki_router, "_wiki_manager_factory", lambda tid: manager)

        dispatcher = _dispatcher()
        _checked_by(dispatcher, support_service)
        _register(dispatcher, "summarizer_agent", ["summarization"])

        async def execute(query, tenant_id, context=None):
            return {
                **_summarizer_envelope(),
                "results": CITED_HITS,
                "written": _written(),
            }

        dispatcher._execute_summarization_task = execute

        await dispatcher.dispatch(
            "summarizer_agent",
            "summarize the clip",
            context={
                "tenant_id": TENANT,
                "conversation_history": AUTO_FILE_HISTORY,
            },
        )
        await _drain_background(dispatcher)

        mapping = DocumentFieldMapping.from_dict(
            json.loads(Path("configs/schemas/wiki_pages_schema.json").read_text())[
                "document_mapping"
            ]
        )
        session_pages = [
            fed["document"].to_schema_fields(mapping)
            for fed in backend.fed
            if fed["document"].to_schema_fields(mapping).get("page_type") == "session"
        ]
        assert len(session_pages) == 1
        page = session_pages[0]
        assert page["content"] == WRITTEN_TEXT
        assert page["title"] == "Session — summarize the clip"
        assert page["agent_used"] == "summarizer_agent"
        assert (page["origin"], json.loads(page["sources"])) == (
            WIKI_ORIGIN_FILED,
            ["doc-day", "doc-dusk"],
        )

    async def test_error_envelope_files_nothing(self, monkeypatch):
        from cogniverse_agents.wiki.wiki_manager import WikiManager
        from cogniverse_runtime.routers import wiki as wiki_router

        backend = _RecordingBackend()
        manager = WikiManager(
            backend_resolver=lambda: backend,
            tenant_id=TENANT,
            schema_name="wiki_pages_acme_acme",
        )
        monkeypatch.setattr(manager, "_generate_embedding", lambda *a, **k: [0.1] * 768)
        monkeypatch.setattr(wiki_router, "_wiki_manager_factory", lambda tid: manager)

        dispatcher = _dispatcher()
        _register(dispatcher, "summarizer_agent", ["summarization"])

        async def execute(query, tenant_id, context=None):
            return {
                "status": "error",
                "agent": "summarizer_agent",
                "error": "SummarizerError: LM endpoint refused the connection",
            }

        dispatcher._execute_summarization_task = execute

        await dispatcher.dispatch(
            "summarizer_agent",
            "summarize the clip",
            context={
                "tenant_id": TENANT,
                "conversation_history": AUTO_FILE_HISTORY,
            },
        )
        await _drain_background(dispatcher)

        assert backend.fed == []


RUN_QUERY = "compare the bridge clips and write a report"
RUN_ANSWER = "Both clips show the same bridge; the second is filmed at dusk."
RUN_ENTITIES = [
    {"text": "Tower Bridge", "type": "PLACE", "context": "the bridge clips"},
    {"text": "River Thames", "type": "PLACE", "context": "over the river"},
    {"text": "Cyclist", "type": "PERSON", "context": "a cyclist crossing"},
]


def _run_envelope(status: str, missing: str = "") -> Dict[str, Any]:
    """The envelope ``_execute_orchestration_task`` returns for a run whose
    entity extraction and report steps answered, carrying a written answer
    that leaves ``missing`` unanswered."""
    return {
        "status": status,
        "results": CITED_HITS,
        "written": _written(missing),
        "agent": "orchestrator_agent",
        "message": f"Orchestrated '{RUN_QUERY[:50]}' via A2A pipeline",
        "orchestration_result": {
            "query": RUN_QUERY,
            "agent_results": {
                "entity_extraction_agent": {
                    "status": "success",
                    "agent": "entity_extraction_agent",
                    "entities": RUN_ENTITIES,
                },
                "detailed_report_agent": {
                    "status": "success",
                    "agent": "detailed_report_agent",
                    "answer": RUN_ANSWER,
                },
            },
            "final_output": {"status": status, "answer": RUN_ANSWER},
        },
        "gateway_context": None,
    }


def _wiki_on(monkeypatch) -> tuple[_RecordingBackend, List[str]]:
    """A real WikiManager over a recording backend as every tenant's wiki, and
    the tenants a manager was resolved for."""
    from cogniverse_agents.wiki.wiki_manager import WikiManager
    from cogniverse_runtime.routers import wiki as wiki_router

    backend = _RecordingBackend()
    manager = WikiManager(
        backend_resolver=lambda: backend,
        tenant_id=TENANT,
        schema_name="wiki_pages_acme_acme",
    )
    monkeypatch.setattr(manager, "_generate_embedding", lambda *a, **k: [0.1] * 768)
    resolved: List[str] = []

    def factory(tenant_id: str):
        resolved.append(tenant_id)
        return manager

    monkeypatch.setattr(wiki_router, "_wiki_manager_factory", factory)
    return backend, resolved


def _fed_pages(backend: _RecordingBackend) -> List[Dict[str, Any]]:
    from cogniverse_sdk.document import DocumentFieldMapping

    mapping = DocumentFieldMapping.from_dict(
        json.loads(Path("configs/schemas/wiki_pages_schema.json").read_text())[
            "document_mapping"
        ]
    )
    return [fed["document"].to_schema_fields(mapping) for fed in backend.fed]


class TestAnOrchestratedRunIsFiledOnce:
    """A run is one interaction. Its steps file nothing while it runs, so no
    later step can retrieve a page the run itself wrote; the run's written
    answer is filed by the dispatch that started it, and only when it leaves
    nothing unanswered."""

    async def _post_step(self, dispatcher: AgentDispatcher, context: Dict[str, Any]):
        import httpx
        from fastapi import FastAPI

        from cogniverse_runtime.routers import agents as agents_router

        app = FastAPI()
        app.include_router(agents_router.router, prefix="/agents")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://runtime"
        ) as client:
            response = await client.post(
                "/agents/detailed_report_agent/process",
                json={
                    "agent_name": "detailed_report_agent",
                    "query": RUN_QUERY,
                    "context": context,
                },
            )
        assert response.status_code == 200, response.text
        await _drain_background(dispatcher)
        return response.json()

    def _report_dispatcher(self, monkeypatch, support) -> AgentDispatcher:
        from cogniverse_runtime.routers import agents as agents_router

        dispatcher = _dispatcher()
        _checked_by(dispatcher, support)
        _register(dispatcher, "detailed_report_agent", ["detailed_report"])

        async def execute(query, tenant_id, context=None):
            return {
                "status": "success",
                "agent": "detailed_report_agent",
                "answer": RUN_ANSWER,
                "results": CITED_HITS,
                "written": _written(),
            }

        dispatcher._execute_detailed_report_task = execute
        monkeypatch.setattr(agents_router, "_ensure_dispatcher", lambda: dispatcher)
        return dispatcher

    async def test_a_report_dispatched_on_its_own_is_filed(
        self, monkeypatch, support_service
    ):
        backend, resolved = _wiki_on(monkeypatch)
        dispatcher = self._report_dispatcher(monkeypatch, support_service)

        result = await self._post_step(dispatcher, {"tenant_id": TENANT})

        assert result["answer"] == RUN_ANSWER
        assert resolved == [TENANT]
        assert [
            (page["agent_used"], page["content"])
            for page in _fed_pages(backend)
            if page["page_type"] == "session"
        ] == [("detailed_report_agent", WRITTEN_TEXT)]

    async def test_the_same_report_as_a_step_of_a_run_files_nothing(
        self, monkeypatch, support_service
    ):
        """The context is the one the orchestrator sends with every step, over
        the route its steps are posted to."""
        from cogniverse_agents.orchestrator_agent import step_context

        backend, resolved = _wiki_on(monkeypatch)
        dispatcher = self._report_dispatcher(monkeypatch, support_service)

        result = await self._post_step(dispatcher, step_context(TENANT, "sess-1"))

        assert result["answer"] == RUN_ANSWER
        assert (resolved, backend.fed, support_service["seen"]) == ([], [], [])

    async def test_a_report_that_must_not_be_learned_from_files_nothing(
        self, monkeypatch, support_service
    ):
        backend, resolved = _wiki_on(monkeypatch)
        dispatcher = self._report_dispatcher(monkeypatch, support_service)

        learned = await self._post_step(dispatcher, {"tenant_id": TENANT})
        filed = list(backend.fed)
        unlearned = await self._post_step(
            dispatcher, {"tenant_id": TENANT, "learn": False}
        )

        assert unlearned == learned
        assert (resolved, backend.fed) == ([TENANT], filed)
        assert len(support_service["seen"]) == 1

    async def test_a_learn_option_that_is_not_a_boolean_is_refused(
        self, monkeypatch, support_service
    ):
        backend, resolved = _wiki_on(monkeypatch)
        dispatcher = self._report_dispatcher(monkeypatch, support_service)

        with pytest.raises(ValueError) as refused:
            await dispatcher.dispatch(
                "detailed_report_agent",
                RUN_QUERY,
                context={"tenant_id": TENANT, "learn": "false"},
            )

        assert (
            str(refused.value) == "context['learn'] must be true or false, got 'false'"
        )
        assert (resolved, backend.fed) == ([], [])

    async def test_concurrent_requests_are_filed_by_their_own_learn_option(
        self, monkeypatch, support_service
    ):
        """Four learning and four non-learning requests in flight together on
        one dispatcher: the four learning questions are filed. A request made
        inside a non-learning one does not learn either, and the option ends
        with its request."""
        from cogniverse_agents.memory_aware_mixin import request_learns

        backend, _ = _wiki_on(monkeypatch)
        dispatcher = self._report_dispatcher(monkeypatch, support_service)
        execute = dispatcher._execute_detailed_report_task
        together = asyncio.Barrier(8)
        seen: Dict[str, bool] = {}

        async def held(query, tenant_id, context=None):
            seen[query] = request_learns()
            if not query.startswith("nested"):
                await together.wait()
            if query == "quiet 0":
                await dispatcher.dispatch(
                    "detailed_report_agent", "nested", context={"tenant_id": TENANT}
                )
            return await execute(query, tenant_id, context)

        dispatcher._execute_detailed_report_task = held
        await asyncio.gather(
            *(
                dispatcher.dispatch(
                    "detailed_report_agent",
                    f"{name} {i}",
                    context={"tenant_id": TENANT, "learn": learn},
                )
                for i in range(4)
                for name, learn in (("loud", True), ("quiet", False))
            )
        )
        await _drain_background(dispatcher)

        assert seen == {
            **{f"loud {i}": True for i in range(4)},
            **{f"quiet {i}": False for i in range(4)},
            "nested": False,
        }
        assert sorted(
            page["title"]
            for page in _fed_pages(backend)
            if page["page_type"] == "session"
        ) == [f"Session — loud {i}" for i in range(4)]
        assert request_learns() is True

    async def _dispatch_run(self, monkeypatch, support, status: str, missing=""):
        backend, resolved = _wiki_on(monkeypatch)
        dispatcher = _dispatcher()
        _checked_by(dispatcher, support)
        _register(dispatcher, "orchestrator_agent", ["orchestration"])

        async def execute(query, context, tenant_id):
            return _run_envelope(status, missing)

        dispatcher._execute_orchestration_task = execute
        result = await dispatcher.dispatch(
            "orchestrator_agent", RUN_QUERY, context={"tenant_id": TENANT}
        )
        await _drain_background(dispatcher)
        return result, backend, resolved

    async def test_a_successful_run_is_filed_once_as_its_written_answer(
        self, monkeypatch, support_service
    ):
        result, backend, resolved = await self._dispatch_run(
            monkeypatch, support_service, "success"
        )

        assert result["answer"] == RUN_ANSWER
        assert resolved == [TENANT]
        pages = _fed_pages(backend)
        assert sorted((page["page_type"], page["title"]) for page in pages) == [
            ("index", f"Wiki Index — {TENANT}"),
            ("session", f"Session — {RUN_QUERY}"),
        ]
        [session] = [page for page in pages if page["page_type"] == "session"]
        assert (session["agent_used"], session["content"]) == (
            "orchestrator_agent",
            WRITTEN_TEXT,
        )
        assert json.loads(session["entities"]) == []
        assert json.loads(session["sources"]) == ["doc-day", "doc-dusk"]

    async def test_a_partial_run_is_not_filed(
        self, monkeypatch, support_service, caplog
    ):
        with caplog.at_level(
            logging.INFO, logger="cogniverse_runtime.agent_dispatcher"
        ):
            result, backend, resolved = await self._dispatch_run(
                monkeypatch, support_service, "partial", missing="the second bridge"
            )

        assert result["answer"] == RUN_ANSWER
        assert (resolved, backend.fed, support_service["seen"]) == ([], [], [])
        assert [
            record.getMessage()
            for record in caplog.records
            if "Wiki filing" in record.getMessage()
        ] == [
            f"Wiki filing skipped for orchestrator_agent (tenant={TENANT}): "
            "the answer leaves 'the second bridge' unanswered"
        ]

    async def test_concurrent_steps_and_their_run_file_one_session(
        self, monkeypatch, support_service
    ):
        """Eight step dispatches and the run that owns them finish together,
        each carrying the same written answer: the wiki holds the run's
        session and no step's, and only the run's answer is checked."""
        from cogniverse_agents.orchestrator_agent import step_context

        backend, resolved = _wiki_on(monkeypatch)
        dispatcher = _dispatcher()
        _checked_by(dispatcher, support_service)
        _register(dispatcher, "orchestrator_agent", ["orchestration"])
        _register(dispatcher, "detailed_report_agent", ["detailed_report"])
        steps = 8
        together = asyncio.Barrier(steps + 1)

        async def report(query, tenant_id, context=None):
            await together.wait()
            return {
                "status": "success",
                "agent": "detailed_report_agent",
                "answer": RUN_ANSWER,
                "results": CITED_HITS,
                "written": _written(),
            }

        async def run(query, context, tenant_id):
            await together.wait()
            return _run_envelope("success")

        dispatcher._execute_detailed_report_task = report
        dispatcher._execute_orchestration_task = run

        await asyncio.gather(
            dispatcher.dispatch(
                "orchestrator_agent", RUN_QUERY, context={"tenant_id": TENANT}
            ),
            *(
                dispatcher.dispatch(
                    "detailed_report_agent", RUN_QUERY, context=step_context(TENANT)
                )
                for _ in range(steps)
            ),
        )
        await _drain_background(dispatcher)

        assert together.n_waiting == 0
        assert resolved == [TENANT]
        assert [
            page["agent_used"]
            for page in _fed_pages(backend)
            if page["page_type"] == "session"
        ] == ["orchestrator_agent"]
        assert len(support_service["seen"]) == 1

    async def test_a_wiki_that_cannot_be_written_leaves_the_run_answered(
        self, monkeypatch, support_service, caplog
    ):
        from cogniverse_runtime.routers import wiki as wiki_router

        def unreachable(tenant_id: str):
            raise ConnectionError("wiki backend refused the connection")

        monkeypatch.setattr(wiki_router, "_wiki_manager_factory", unreachable)
        dispatcher = _dispatcher()
        _checked_by(dispatcher, support_service)
        _register(dispatcher, "orchestrator_agent", ["orchestration"])

        async def execute(query, context, tenant_id):
            return _run_envelope("success")

        dispatcher._execute_orchestration_task = execute
        with caplog.at_level(
            logging.ERROR, logger="cogniverse_runtime.agent_dispatcher"
        ):
            result = await dispatcher.dispatch(
                "orchestrator_agent", RUN_QUERY, context={"tenant_id": TENANT}
            )
            await _drain_background(dispatcher)

        assert (result["status"], result["answer"]) == ("success", RUN_ANSWER)
        assert [record.getMessage() for record in caplog.records] == [
            f"Wiki filing failed for orchestrator_agent (tenant={TENANT}): "
            "ConnectionError: wiki backend refused the connection"
        ]


class TestEgressMapIsDerivedFromTheRegistry:
    def test_map_covers_a_newly_registered_agent(self):
        dispatcher = _dispatcher()
        _register(dispatcher, "synthetic_probe_agent", ["retrieval", "summarization"])
        _register(dispatcher, "synthetic_talker_agent", ["text_generation"])

        kinds = dispatcher.egress_endpoint_kinds()

        assert kinds["synthetic_probe_agent"] == frozenset({"vespa", "llm"})
        assert kinds["synthetic_talker_agent"] == frozenset({"llm"})

    def test_shipped_agents_keep_their_endpoint_kinds(self):
        dispatcher = _dispatcher()
        _register(dispatcher, "search_agent", ["search", "video_search", "retrieval"])
        _register(dispatcher, "summarizer_agent", ["summarization", "text_generation"])
        _register(dispatcher, "coding_agent", ["coding", "code_generation"])
        _register(dispatcher, "orchestrator_agent", ["orchestration", "planning"])

        kinds = dispatcher.egress_endpoint_kinds()

        assert kinds["search_agent"] == frozenset({"vespa", "llm"})
        assert kinds["summarizer_agent"] == frozenset({"llm"})
        assert kinds["coding_agent"] == frozenset({"vespa", "llm"})
        assert kinds["orchestrator_agent"] == frozenset({"llm"})
        # The gateway path consults the routing_agent policy, which is not a
        # registered agent name: it still reaches the LM.
        assert dispatcher._egress_kinds_for("routing_agent") == frozenset({"llm"})


class TestEgressRefusalIsEnforcedForCodingAndOrchestrator:
    ALLOW_VESPA_ONLY = {
        "network_policies": {
            "egress": [{"host": "localhost", "port": 8080, "protocol": "tcp"}],
            "deny_all_other": True,
        }
    }

    def _dispatcher_with_endpoints(self, agent_name: str) -> AgentDispatcher:
        dispatcher = _dispatcher({agent_name: self.ALLOW_VESPA_ONLY})
        dispatcher._system_endpoints = lambda tenant_id: {
            "vespa": {"host": "localhost", "port": 8080, "protocol": "tcp"},
            "llm": {"host": "llm.example.com", "port": 11434, "protocol": "tcp"},
        }
        return dispatcher

    def test_coding_agent_llm_hop_off_the_allowlist_is_reported(self):
        dispatcher = self._dispatcher_with_endpoints("coding_agent")
        _register(dispatcher, "coding_agent", ["coding", "code_generation"])

        assert dispatcher._verify_egress("coding_agent", TENANT) == [
            {
                "host": "llm.example.com",
                "port": 11434,
                "protocol": "tcp",
                "reason": (
                    "host=llm.example.com port=11434 protocol=tcp "
                    "not in egress allowlist for agent=coding_agent"
                ),
            }
        ]

    def test_orchestrator_agent_llm_hop_off_the_allowlist_is_reported(self):
        dispatcher = self._dispatcher_with_endpoints("orchestrator_agent")
        _register(dispatcher, "orchestrator_agent", ["orchestration", "planning"])

        assert dispatcher._verify_egress("orchestrator_agent", TENANT) == [
            {
                "host": "llm.example.com",
                "port": 11434,
                "protocol": "tcp",
                "reason": (
                    "host=llm.example.com port=11434 protocol=tcp "
                    "not in egress allowlist for agent=orchestrator_agent"
                ),
            }
        ]

    async def test_coding_dispatch_verifies_before_any_other_work(self):
        """The coding path ran unchecked: pin that the verification happens,
        and that it happens before the agent is built."""
        dispatcher = self._dispatcher_with_endpoints("coding_agent")
        _register(dispatcher, "coding_agent", ["coding", "code_generation"])
        calls: List[Any] = []
        bound: List[Any] = []

        class _Verified(RuntimeError):
            pass

        def record(agent_name, endpoints, endpoint_bindings):
            calls.append((agent_name, endpoints))
            bound.append(endpoint_bindings)
            raise _Verified("verified")

        dispatcher.validate_dispatch_endpoints = record

        with pytest.raises(_Verified):
            await dispatcher._execute_coding_task("fix the test", TENANT, {})

        assert calls == [
            (
                "coding_agent",
                [
                    {"host": "localhost", "port": 8080, "protocol": "tcp"},
                    {"host": "llm.example.com", "port": 11434, "protocol": "tcp"},
                ],
            )
        ]
        assert bound == [
            {
                ("localhost", 8080): ("localhost", 8080),
                DEFAULT_LLM_ADDRESS: ("llm.example.com", 11434),
            }
        ]

    async def test_orchestration_dispatch_verifies_before_any_other_work(self):
        dispatcher = self._dispatcher_with_endpoints("orchestrator_agent")
        _register(dispatcher, "orchestrator_agent", ["orchestration", "planning"])
        calls: List[Any] = []
        bound: List[Any] = []

        class _Verified(RuntimeError):
            pass

        def record(agent_name, endpoints, endpoint_bindings):
            calls.append((agent_name, endpoints))
            bound.append(endpoint_bindings)
            raise _Verified("verified")

        dispatcher.validate_dispatch_endpoints = record

        with pytest.raises(_Verified):
            await dispatcher._execute_orchestration_task("plan it", {}, TENANT)

        assert calls == [
            (
                "orchestrator_agent",
                [{"host": "llm.example.com", "port": 11434, "protocol": "tcp"}],
            )
        ]
        assert bound == [
            {
                ("localhost", 8080): ("localhost", 8080),
                DEFAULT_LLM_ADDRESS: ("llm.example.com", 11434),
            }
        ]

    async def test_unparseable_endpoint_does_not_fail_the_dispatch(self):
        """The pre-flight is a drift detector: an address that does not parse
        drops out of the check instead of turning the dispatch into an error."""
        dispatcher = _dispatcher({"summarizer_agent": self.ALLOW_VESPA_ONLY})
        _register(dispatcher, "summarizer_agent", ["summarization"])

        class _BrokenSystemConfig:
            backend_url = "http://localhost"
            backend_port = "not-a-port"
            inference_service_urls: Dict[str, str] = {}
            embedding_model = DEFAULT_TEXT_EMBEDDING_MODEL

        dispatcher._config_manager = _BrokenConfigManager(_BrokenSystemConfig())

        api_base = (
            get_config(tenant_id=TENANT, config_manager=create_default_config_manager())
            .get_llm_config()
            .primary.api_base
        )
        resolved = urlparse(api_base if "://" in api_base else f"http://{api_base}")
        # An api_base that carries a scheme but no port connects on that
        # scheme's port; only a schemeless address falls back to the local
        # LM port.
        scheme_port = (
            _SCHEME_PORTS.get(resolved.scheme, 11434) if "://" in api_base else 11434
        )

        endpoints = dispatcher._system_endpoints(TENANT)
        # The unparseable backend address drops out; the LM endpoint the
        # tenant's config resolves is still checked.
        assert set(endpoints) == {"llm"}
        assert endpoints["llm"] == {
            "host": resolved.hostname,
            "port": resolved.port or scheme_port,
            "protocol": "tcp",
        }

        llm = endpoints["llm"]
        assert dispatcher._verify_egress("summarizer_agent", TENANT) == [
            {
                **llm,
                "reason": (
                    f"host={llm['host']} port={llm['port']} protocol=tcp "
                    "not in egress allowlist for agent=summarizer_agent"
                ),
            }
        ]

    def test_unreadable_system_config_skips_the_check_and_says_so(self, caplog):
        """A config-store outage must not fail the dispatch, and must not pass
        the drift check in silence either: the skip names the tenant."""

        class _DownConfigManager:
            def get_system_config(self):
                raise ConnectionError("config store refused the connection")

        dispatcher = _dispatcher({"summarizer_agent": self.ALLOW_VESPA_ONLY})
        _register(dispatcher, "summarizer_agent", ["summarization"])
        dispatcher._config_manager = _DownConfigManager()

        with caplog.at_level(logging.WARNING):
            assert dispatcher._system_endpoints(TENANT) == {}
            assert dispatcher._verify_egress("summarizer_agent", TENANT) == []

        skipped = (
            "Egress pre-flight skipped for tenant acme:acme: the system config "
            "is unreadable (config store refused the connection)"
        )
        # Once for the direct call above, once for the call inside the verify.
        assert [
            record.getMessage()
            for record in caplog.records
            if record.name == "cogniverse_runtime.agent_dispatcher"
        ] == [skipped, skipped]

    def test_search_agent_vespa_hop_on_the_allowlist_is_not_reported(self):
        dispatcher = self._dispatcher_with_endpoints("search_agent")
        _register(dispatcher, "search_agent", ["search", "retrieval"])
        dispatcher._system_endpoints = lambda tenant_id: {
            "vespa": {"host": "localhost", "port": 8080, "protocol": "tcp"},
        }

        assert dispatcher._verify_egress("search_agent", TENANT) == []


class TestHistoryRewriteAcceptsAReplayedToolCallTurn:
    async def test_assistant_turn_without_content_round_trips(self):
        dispatcher = _dispatcher()
        seen: Dict[str, Any] = {}

        class _RecordingRewriter:
            async def acall(self, query, conversation_history):
                seen["history"] = conversation_history
                seen["query"] = query
                return dataclasses.make_dataclass(
                    "_Prediction",
                    [("refers_to_history", str), ("rewritten_query", str)],
                )("refers_back", "where is the blue bike")

        dispatcher._query_rewriter = _RecordingRewriter()

        rewritten = await dispatcher._rewrite_query_with_history(
            "and the blue one",
            [
                {"role": "user", "content": "find the red bike"},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]},
                {"role": "tool", "content": "read_file -> ok"},
            ],
        )

        assert rewritten == "where is the blue bike"
        assert seen["query"] == "and the blue one"
        assert seen["history"] == (
            "user: find the red bike\nassistant: \ntool: read_file -> ok"
        )
