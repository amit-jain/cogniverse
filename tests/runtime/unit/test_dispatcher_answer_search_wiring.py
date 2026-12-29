"""The dispatcher feeds answer agents real search results, not an empty list.

``_execute_detailed_report_task`` / ``_execute_summarization_task`` previously
built their ``ReportRequest`` / ``SummaryRequest`` with ``search_results=[]``, so
a directly-dispatched report/summary was ungrounded and answer-time keyframe
injection had no hits to resolve. These tests pin that the dispatch now grounds
the answer in results the caller threaded through ``context["search_results"]``
when present, else in a fresh search, and that a threaded set skips the redundant
search.
"""

import asyncio
import contextlib
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from cogniverse_agents.audio_analysis_agent import AudioResult
from cogniverse_agents.document_agent import DocumentResult
from cogniverse_agents.gateway_agent import GatewayAgent as RealGatewayAgent
from cogniverse_agents.image_search_agent import ImageResult
from cogniverse_agents.search_agent import (
    QUERY_REWRITE_BUDGET_S,
    QUERY_REWRITE_FAILED,
    QUERY_REWRITE_TIMED_OUT,
)
from cogniverse_agents.search_agent import SearchAgent as RealSearchAgent
from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_foundation.config.unified_config import (
    BackendProfileConfig,
    SystemConfig,
)
from cogniverse_runtime.agent_dispatcher import (
    GROUNDING_NO_DEPLOYED_SCHEMA_FOR_PROFILE,
    GROUNDING_NO_PROFILE_FOR_MODALITY,
    GROUNDING_NO_SERVABLE_PROFILE,
    GROUNDING_SEARCH_RESERVE_S,
    GROUNDING_SEARCH_TIMEOUT_KEY,
    GROUNDING_SEARCHED,
    GROUNDING_SEARCHED_DEGRADED,
    GROUNDING_TENANT_DEFAULT_PROFILE,
    GROUNDING_THREADED,
    AgentDispatcher,
    AnswerGrounding,
    AnswerGroundingUnavailable,
    _flatten_search_hit,
    fuse_hits,
)
from tests.utils.memory_store import (
    InMemoryConfigStore,
    register_deployed_schema,
    serve_listed_profiles_as_backend_config,
)
from tests.utils.shipped_agents import serve_shipped_routes, shipped_endpoint


def _registry_mock() -> MagicMock:
    """A registry stand-in whose shared-store refresh does nothing."""
    registry = serve_shipped_routes(MagicMock())
    registry.refresh = AsyncMock()
    return registry


_SHIPPED_CONFIG = json.loads(
    (Path(__file__).resolve().parents[3] / "configs" / "config.json").read_text()
)
_SHIPPED_PROFILE_DATA = _SHIPPED_CONFIG["backend"]["profiles"]
_SHIPPED_ACTIVE_PROFILE = _SHIPPED_CONFIG["active_video_profile"]
_SHIPPED_GROUNDING_BUDGET_S = _SHIPPED_CONFIG[GROUNDING_SEARCH_TIMEOUT_KEY]


def _fake_config_get(active_video_profile=None):
    """``ConfigUtils.get`` for a fake config.

    The shipped grounding budget always resolves, so the bound the answer path
    reads is exercised rather than bypassed by a fake that answers None.
    """

    def get(key, default=None):
        if key == "active_video_profile":
            return active_video_profile if active_video_profile else default
        if key == GROUNDING_SEARCH_TIMEOUT_KEY:
            return _SHIPPED_GROUNDING_BUDGET_S
        return default

    return get


_SHIPPED_PROFILES = {
    name: BackendProfileConfig.from_dict(name, data)
    for name, data in _SHIPPED_PROFILE_DATA.items()
}
_SHIPPED_SERVICE_URLS = {
    service: "http://inference.test"
    for data in _SHIPPED_PROFILE_DATA.values()
    for service in [(data.get("inference_services") or {}).get("embedding")]
    if service
}


def _profile_names_of_type(*types: str) -> list[str]:
    """Shipped profile names of these declared types, in servable order."""
    from cogniverse_synthetic.utils.profile_servability import PROFILE_TYPE_ORDER

    return [
        name
        for name, profile in sorted(
            _SHIPPED_PROFILES.items(),
            key=lambda item: (
                PROFILE_TYPE_ORDER.get(
                    (item[1].type or "").lower(), len(PROFILE_TYPE_ORDER)
                ),
                item[0],
            ),
        )
        if (profile.type or "").lower() in types
    ]


def _config_manager(
    profiles=None, service_urls=None, active_profile=None, deployed=None
):
    """ConfigManager double shaped like the real one the dispatcher reads.

    ``list_backend_profiles`` returns BackendProfileConfig values,
    ``get_system_config`` a real SystemConfig, and ``store`` a real in-memory
    ConfigStore carrying the tenant's schema-registry rows, so servable-profile
    derivation runs the production code path — including the deployed-schema
    half — instead of a MagicMock that answers anything. ``deployed`` names the
    base schemas registered for the tenant; None registers every profile's own.
    """
    config_manager = MagicMock()
    config_manager.get_system_config.return_value = SystemConfig(
        backend_url="http://localhost",
        backend_port=8080,
        inference_service_urls=dict(
            _SHIPPED_SERVICE_URLS if service_urls is None else service_urls
        ),
    )
    tenant_profiles = dict(_SHIPPED_PROFILES if profiles is None else profiles)
    config_manager.list_backend_profiles.return_value = tenant_profiles
    config_manager.active_profile = active_profile
    store = InMemoryConfigStore()
    store.initialize()
    config_manager.store = store
    if deployed is None:
        deployed = [
            profile.schema_name or name for name, profile in tenant_profiles.items()
        ]
    for base_schema_name in deployed:
        register_deployed_schema(config_manager, "acme:acme", base_schema_name)
    serve_listed_profiles_as_backend_config(config_manager)
    return config_manager


@pytest.fixture
def dispatcher():
    return AgentDispatcher(
        agent_registry=_registry_mock(),
        config_manager=_config_manager(),
        schema_loader=MagicMock(),
    )


@dataclass
class _FakeReport:
    executive_summary: str = "ok"
    detailed_findings: list = None
    visual_analysis: list = None
    technical_details: list = None
    recommendations: list = None
    confidence_assessment: dict = None
    thinking_phase: dict = None
    metadata: dict = None


def _s3_hit(seg):
    return {
        "document_id": f"v_{seg}",
        "score": 0.9,
        "metadata": {
            "source_url": "s3://cogniverse-ingest/acme:acme/vid.mp4",
            "video_id": "vid",
            "segment_id": seg,
        },
    }


class _CaptureAgent:
    """Stands in for DetailedReportAgent/SummarizerAgent, capturing the request
    its generate/summarize method receives so the test can assert what the
    dispatch fed it."""

    captured = {}

    def __init__(self, *args, **kwargs):
        pass

    async def process(self, typed_input):
        from cogniverse_agents.detailed_report_agent import DetailedReportOutput

        _CaptureAgent.captured["request"] = typed_input
        return DetailedReportOutput(executive_summary="ok")

    async def summarize(self, request):
        _CaptureAgent.captured["request"] = request
        _CaptureAgent.captured["span_open_during_summarize"] = (
            _CaptureAgent.captured.get("span_open", False)
        )
        return _FakeReport()

    @contextlib.contextmanager
    def process_span(self, typed_input):
        _CaptureAgent.captured["span_input"] = typed_input
        _CaptureAgent.captured["span_open"] = True
        try:
            yield
        finally:
            _CaptureAgent.captured["span_open"] = False


class _SearchAgentStub(RealSearchAgent):
    def __init__(self, profile):
        self.telemetry_manager = None
        self._input_rails = None
        self._output_rails = None
        self._profile = profile

    async def _process_impl(self, inp):
        from cogniverse_agents.search_agent import SearchOutput

        return SearchOutput(
            query=inp.query,
            profile=self._profile,
            search_mode="single_profile",
        )


class _AsyncReturn:
    """Callable returning ``value`` from a coroutine, for seam replacement."""

    def __init__(self, value):
        self._value = value

    async def __call__(self, *args, **kwargs):
        return self._value


@pytest.mark.unit
@pytest.mark.asyncio
class TestResolveAnswerSearchResults:
    async def test_uses_threaded_context_results_without_searching(self, dispatcher):
        threaded = [_s3_hit(0), _s3_hit(1)]
        searched = []

        async def _no_search(*a, **k):
            searched.append(1)
            return {"results": []}

        dispatcher._execute_search_task = _no_search
        out = await dispatcher._resolve_answer_search_results(
            "q", "acme:acme", {"search_results": threaded}, top_k=20
        )
        assert out.hits == [_flatten_search_hit(h) for h in threaded]
        assert out.state == GROUNDING_THREADED
        assert out.profiles == ()
        assert searched == [], (
            "threaded results present — must not run a redundant search"
        )

    async def test_searches_when_context_has_no_results(self, dispatcher):
        hits = [_s3_hit(3)]

        async def _search(query, tenant_id, top_k, **kw):
            assert top_k == 20
            return {"results": hits}

        dispatcher._execute_search_task = _search
        out = await dispatcher._resolve_answer_search_results(
            "q", "acme:acme", None, top_k=20
        )
        assert out.hits == [_flatten_search_hit(h) for h in hits]
        assert out.state == GROUNDING_SEARCHED

    async def test_empty_threaded_list_falls_through_to_search(self, dispatcher):
        hits = [_s3_hit(4)]

        async def _search(*a, **k):
            return {"results": hits}

        dispatcher._execute_search_task = _search
        out = await dispatcher._resolve_answer_search_results(
            "q", "acme:acme", {"search_results": []}, top_k=10
        )
        assert out.hits == [_flatten_search_hit(h) for h in hits]
        assert out.state == GROUNDING_SEARCHED

    async def test_non_dict_threaded_items_fall_through_to_search(self, dispatcher):
        """An external caller's context["search_results"] of non-dicts must not
        crash the answer agent — filter them out and run a fresh search."""
        hits = [_s3_hit(6)]

        async def _search(*a, **k):
            return {"results": hits}

        dispatcher._execute_search_task = _search
        out = await dispatcher._resolve_answer_search_results(
            "q", "acme:acme", {"search_results": ["foo", "bar", 1]}, top_k=10
        )
        assert out.hits == [_flatten_search_hit(h) for h in hits]
        assert out.state == GROUNDING_SEARCHED

    async def test_search_failure_fails_the_turn(self, dispatcher):
        """An unreachable search backend fails the answer.

        The agent writes its answer from the retrieved content; with none it
        narrates the query back. Returning that as a successful answer tells
        the caller a failed turn succeeded, so the failure propagates instead.
        """

        async def _boom(*a, **k):
            raise RuntimeError("embedding service unreachable")

        dispatcher._execute_search_task = _boom
        with pytest.raises(AnswerGroundingUnavailable) as failure:
            await dispatcher._resolve_answer_search_results(
                "explain deep learning", "acme:acme", None, top_k=10
            )
        searchable = tuple(
            _profile_names_of_type(
                "video", "image", "audio", "document", "wiki", "code"
            )
        )
        assert failure.value.tenant_id == "acme:acme"
        assert failure.value.profiles == searchable
        assert (
            failure.value.reason
            == "search failed: RuntimeError('embedding service unreachable')"
        )
        assert str(failure.value) == (
            f"Answer grounding for tenant acme:acme over {', '.join(searchable)} "
            "is unavailable: search failed: RuntimeError('embedding service "
            "unreachable')"
        )

    async def test_search_that_exceeds_its_budget_fails_the_turn(self, dispatcher):
        """A grounding search that runs past its budget is an unknown result.

        The summarizer would otherwise write from the query alone while the
        search is still running, and report that as a complete answer.
        """
        entered = asyncio.Event()

        async def _hang(*a, **k):
            entered.set()
            await asyncio.sleep(3600)

        dispatcher._execute_search_task = _hang
        dispatcher._grounding_search_budget_s = _AsyncReturn(0.05)

        with pytest.raises(AnswerGroundingUnavailable) as failure:
            await dispatcher._resolve_answer_search_results(
                "explain deep learning", "acme:acme", None, top_k=10
            )

        assert entered.is_set() is True
        assert failure.value.reason == "search exceeded its 0.1s budget"
        assert type(failure.value.__cause__) is asyncio.TimeoutError

    async def test_profile_resolution_failure_fails_the_turn(self, dispatcher):
        """The profile plan is a config read; when it fails nothing was searched."""
        searched = []

        async def _search(*a, **k):
            searched.append(1)
            return {"results": []}

        async def _plan_down(*a, **k):
            raise ConnectionError("config store unreachable")

        dispatcher._execute_search_task = _search
        dispatcher._grounding_plan = _plan_down

        with pytest.raises(AnswerGroundingUnavailable) as failure:
            await dispatcher._resolve_answer_search_results(
                "explain deep learning", "acme:acme", None, top_k=10
            )

        assert searched == []
        assert failure.value.profiles == ()
        assert failure.value.reason == (
            "profile resolution failed: ConnectionError('config store unreachable')"
        )
        assert str(failure.value) == (
            "Answer grounding for tenant acme:acme over no resolved profile is "
            "unavailable: profile resolution failed: ConnectionError('config "
            "store unreachable')"
        )

    async def test_threaded_results_answer_while_the_search_backend_is_down(
        self, dispatcher
    ):
        """Hits the caller already threaded through never touch the backend."""

        async def _boom(*a, **k):
            raise RuntimeError("embedding service unreachable")

        dispatcher._execute_search_task = _boom
        out = await dispatcher._resolve_answer_search_results(
            "explain deep learning",
            "acme:acme",
            {"search_results": [_s3_hit(9)]},
            top_k=10,
        )
        assert out.state == GROUNDING_THREADED
        assert out.hits == [_flatten_search_hit(_s3_hit(9))]


@pytest.mark.unit
@pytest.mark.asyncio
class TestSearchUsesActiveVideoProfile:
    """_execute_search_task must search the tenant's configured
    ``active_video_profile``, not the hardcoded fallback. The prior code read a
    phantom ``default_profile`` key that never existed in config, so every
    dispatcher-driven search silently ignored the tenant's profile."""

    async def test_search_uses_configured_active_video_profile(
        self, dispatcher, monkeypatch
    ):
        fake_config = MagicMock()
        fake_config.get = _fake_config_get("video_custom_mv_frame")
        monkeypatch.setattr(
            "cogniverse_foundation.config.utils.get_config",
            lambda **kwargs: fake_config,
        )
        captured = {}

        def _capture(profile, tenant_id):
            captured["profile"] = profile
            return _SearchAgentStub(profile)

        dispatcher._get_search_agent = _capture
        dispatcher.consult_egress_policy = lambda *a, **k: None
        dispatcher._verify_egress = lambda *a, **k: None
        dispatcher._apply_artefact_overlay = lambda *a, **k: None

        await dispatcher._execute_search_task("robots", "acme:acme", top_k=5)
        assert captured["profile"] == "video_custom_mv_frame"


@pytest.mark.unit
@pytest.mark.asyncio
class TestAnswerTasksFeedSearchedResults:
    async def test_detailed_report_task_feeds_searched_hits(
        self, dispatcher, monkeypatch
    ):
        hits = [_s3_hit(0), _s3_hit(1)]

        async def _search(query, tenant_id, top_k, **kw):
            return {"results": hits}

        dispatcher._execute_search_task = _search
        dispatcher._init_agent_memory = lambda *a, **k: None
        _CaptureAgent.captured = {}
        monkeypatch.setattr(
            "cogniverse_agents.detailed_report_agent.DetailedReportAgent",
            _CaptureAgent,
        )
        await dispatcher._execute_detailed_report_task("q", "acme:acme")
        assert _CaptureAgent.captured["request"].search_results == [
            _flatten_search_hit(h) for h in hits
        ]

    async def test_summarization_task_feeds_searched_hits(
        self, dispatcher, monkeypatch
    ):
        hits = [_s3_hit(2)]

        async def _search(query, tenant_id, top_k, **kw):
            return {"results": hits}

        dispatcher._execute_search_task = _search
        dispatcher._init_agent_memory = lambda *a, **k: None
        dispatcher.consult_egress_policy = lambda *a, **k: None
        dispatcher._verify_egress = lambda *a, **k: None
        dispatcher._apply_artefact_overlay = lambda *a, **k: None
        _CaptureAgent.captured = {}
        monkeypatch.setattr(
            "cogniverse_agents.summarizer_agent.SummarizerAgent", _CaptureAgent
        )
        await dispatcher._execute_summarization_task("q", "acme:acme")
        assert _CaptureAgent.captured["request"].search_results == [
            _flatten_search_hit(h) for h in hits
        ]
        # The summary runs inside the agent's process span, for its tenant.
        assert _CaptureAgent.captured["span_open_during_summarize"] is True
        assert (
            _CaptureAgent.captured["span_input"].query,
            _CaptureAgent.captured["span_input"].tenant_id,
        ) == ("q", "acme:acme")

    async def test_detailed_report_task_prefers_threaded_context_hits(
        self, dispatcher, monkeypatch
    ):
        threaded = [_s3_hit(5)]

        async def _search(*a, **k):
            raise AssertionError("must not search when context carries results")

        dispatcher._execute_search_task = _search
        dispatcher._init_agent_memory = lambda *a, **k: None
        _CaptureAgent.captured = {}
        monkeypatch.setattr(
            "cogniverse_agents.detailed_report_agent.DetailedReportAgent",
            _CaptureAgent,
        )
        await dispatcher._execute_detailed_report_task(
            "q", "acme:acme", context={"search_results": threaded}
        )
        assert _CaptureAgent.captured["request"].search_results == [
            _flatten_search_hit(h) for h in threaded
        ]


@pytest.mark.unit
class TestSearchBesideRunsEachSourcesOwnSearch:
    @pytest.mark.parametrize(
        "source, expected",
        [
            ("document", ("document", "resolved q", "acme:prod", 7)),
            ("image", ("image", "resolved q", "acme:prod", 7)),
            ("audio", ("audio", "resolved q", "acme:prod", 7)),
            ("video", ("search", "q", "acme:prod", 7, "video", "search_agent")),
            ("code", ("search", "q", "acme:prod", 7, "code", "code_search_agent")),
            ("wiki", ("search", "q", "acme:prod", 7, "wiki", "wiki_search_agent")),
        ],
    )
    async def test_the_search_beside_is_the_one_the_source_is_routed_to(
        self, dispatcher, source, expected
    ):
        calls = []

        def own(name):
            async def search(query, tenant_id, top_k):
                calls.append((name, query, tenant_id, top_k))
                return {"results": [], "ran": name}

            return search

        async def generic(query, tenant_id, top_k, **kw):
            calls.append(
                ("search", query, tenant_id, top_k, kw["modality"], kw["agent_name"])
            )
            return {"results": [], "ran": "search"}

        dispatcher._execute_document_search_task = own("document")
        dispatcher._execute_image_search_task = own("image")
        dispatcher._execute_audio_search_task = own("audio")
        dispatcher._execute_search_task = generic
        dispatcher._resolve_history_query = _AsyncReturn("resolved q")
        dispatcher._grounding_search_budget_s = _AsyncReturn(5.0)
        dispatcher._registry.get_agent = lambda name: shipped_endpoint(
            name, url="http://runtime.test"
        )

        reply = await dispatcher._search_beside(source, "q", "acme:prod", 7, [], {})

        assert calls == [expected]
        assert reply == {"results": [], "ran": expected[0]}


class TestSearchesWithNoSimilarity:
    """The gateway's merged list of a routed search and its paired source's
    search: ranks alternate, each hit tagged with its source and the span of
    the search that returned it."""

    NOTES = {
        "span_id": "00000000000000a1",
        "results": [
            {"document_id": "n1"},
            {"document_id": "n2"},
            {"document_id": "n3"},
        ],
    }
    CODE = {"span_id": "00000000000000b2", "results": [{"id": "c1"}]}

    def test_ranks_alternate_and_the_longer_list_continues(self):
        assert fuse_hits([("document", self.NOTES), ("code", self.CODE)], 10) == [
            {"document_id": "n1", "source": "document", "span_id": "00000000000000a1"},
            {"id": "c1", "source": "code", "span_id": "00000000000000b2"},
            {"document_id": "n2", "source": "document", "span_id": "00000000000000a1"},
            {"document_id": "n3", "source": "document", "span_id": "00000000000000a1"},
        ]

    def test_the_routed_search_leads_whichever_source_it_is(self):
        assert fuse_hits([("code", self.CODE), ("document", self.NOTES)], 3) == [
            {"id": "c1", "source": "code", "span_id": "00000000000000b2"},
            {"document_id": "n1", "source": "document", "span_id": "00000000000000a1"},
            {"document_id": "n2", "source": "document", "span_id": "00000000000000a1"},
        ]

    def test_the_merged_list_stops_at_top_k(self):
        assert fuse_hits([("document", self.NOTES), ("code", self.CODE)], 2) == [
            {"document_id": "n1", "source": "document", "span_id": "00000000000000a1"},
            {"id": "c1", "source": "code", "span_id": "00000000000000b2"},
        ]

    def test_an_empty_routed_search_leaves_the_others_hits(self):
        empty = {"span_id": None, "results": []}
        assert fuse_hits([("document", empty), ("code", self.CODE)], 10) == [
            {"id": "c1", "source": "code", "span_id": "00000000000000b2"},
        ]

    def test_the_replies_own_hits_are_left_untagged(self):
        fuse_hits([("document", self.NOTES), ("code", self.CODE)], 10)
        assert (self.NOTES["results"][0], self.CODE["results"][0]) == (
            {"document_id": "n1"},
            {"id": "c1"},
        )


class TestFlattenSearchHit:
    """The answer agents' text helpers read title/description/video_id at the top
    level; a SearchResult/gateway hit nests them (renamed) under metadata.
    _flatten_search_hit lifts + aliases them so the retrieved text is not lost."""

    def test_lifts_metadata_and_aliases_names(self):
        hit = {
            "id": "vidX_3",
            "document_id": "vidX_3",
            "score": 0.87,
            "metadata": {
                "video_id": "vidX",
                "video_title": "Bushcraft Basics",
                "audio_transcript": "carving a feather stick",
                "source_url": "s3://bucket/acme:acme/vidX.mp4",
                "segment_id": 3,
            },
        }
        flat = _flatten_search_hit(hit)
        # top-level reads the answer agents perform now resolve
        assert flat["video_id"] == "vidX"
        assert flat["title"] == "Bushcraft Basics"
        assert flat["description"] == "carving a feather stick"
        assert flat["text_content"] == "carving a feather stick"
        assert flat["source_url"] == "s3://bucket/acme:acme/vidX.mp4"
        # identity/score preserved, and metadata kept for keyframe resolution
        assert flat["score"] == 0.87
        assert flat["metadata"]["source_url"] == "s3://bucket/acme:acme/vidX.mp4"

    def test_top_level_fields_win_over_metadata(self):
        hit = {"title": "explicit", "score": 0.5, "metadata": {"video_title": "meta"}}
        assert _flatten_search_hit(hit)["title"] == "explicit"

    def test_lifts_document_title_and_full_text(self):
        """A document-profile hit nests document_title/full_text; without lifting
        them the summarizer rendered every source as 'Unknown' with no content."""
        hit = {
            "id": "a1",
            "score": 5.04,
            "metadata": {
                "document_id": "a1",
                "document_title": "Quarterly Report",
                "full_text": "Revenue grew 12% in the zephyrite division.",
            },
        }
        flat = _flatten_search_hit(hit)
        assert flat["title"] == "Quarterly Report"
        assert flat["description"] == "Revenue grew 12% in the zephyrite division."
        assert flat["text_content"] == "Revenue grew 12% in the zephyrite division."

    def test_lifts_audio_title(self):
        hit = {
            "id": "aud1",
            "score": 0.9,
            "metadata": {"audio_title": "Keynote", "audio_transcript": "welcome all"},
        }
        flat = _flatten_search_hit(hit)
        assert flat["title"] == "Keynote"
        assert flat["description"] == "welcome all"

    @pytest.mark.parametrize(
        ("metadata", "expected"),
        [
            (
                {
                    "video_id": "harbour",
                    "video_title": "harbour_dawn.mp4",
                    "segment_description": "A tugboat pushes a barge.",
                    "audio_transcript": "Engines idle.",
                },
                (
                    "harbour_dawn.mp4",
                    "video",
                    "A tugboat pushes a barge.\nEngines idle.",
                ),
            ),
            (
                {
                    "code_id": "tides",
                    "file_path": "src/tides.py",
                    "chunk_name": "parse_tide_table",
                    "source_code": "def parse_tide_table(text): ...",
                },
                (
                    "src/tides.py:parse_tide_table",
                    "code",
                    "def parse_tide_table(text): ...",
                ),
            ),
            (
                {
                    "image_id": "pier",
                    "image_title": "pier.jpg",
                    "image_description": "A wooden pier at low tide.",
                },
                ("pier.jpg", "image", "A wooden pier at low tide."),
            ),
            (
                {
                    "audio_id": "apiary",
                    "audio_title": "apiary.wav",
                    "audio_transcript": "The smoker is lit.",
                },
                ("apiary.wav", "audio", "The smoker is lit."),
            ),
            (
                {
                    "document_id": "silt",
                    "document_title": "silt.md",
                    "full_text": "Silt settles.",
                },
                ("silt.md", "document", "Silt settles."),
            ),
        ],
    )
    def test_every_profile_type_yields_its_title_type_and_content(
        self, metadata, expected
    ):
        flat = _flatten_search_hit({"id": "hit", "score": 1.5, "metadata": metadata})
        assert (flat["title"], flat["content_type"], flat["description"]) == expected
        assert flat["text_content"] == expected[2]

    @pytest.mark.parametrize(
        ("result", "expected"),
        [
            (
                DocumentResult(
                    document_id="silt",
                    document_url="/notes/silt.md",
                    title="silt.md",
                    document_type="md",
                    content_preview="Silt",
                    metadata={"full_text": "Silt settles.", "section_headings": ""},
                ),
                ("silt.md", "document", "Silt settles."),
            ),
            (
                DocumentResult(
                    document_id="chart",
                    document_url="/notes/chart.pdf",
                    title="chart.pdf",
                    page_number=2,
                    content_preview="Depths by month.",
                    strategy_used="visual",
                ),
                ("chart.pdf", "document", "Depths by month."),
            ),
            (
                AudioResult(
                    audio_id="apiary",
                    audio_url="s3://b/apiary.wav",
                    title="apiary.wav",
                    transcript="The smoker is lit.",
                ),
                ("apiary.wav", "audio", "The smoker is lit."),
            ),
            (
                ImageResult(
                    image_id="pier",
                    image_url="s3://b/pier.jpg",
                    title="pier.jpg",
                    description="A wooden pier at low tide.",
                ),
                ("pier.jpg", "image", "A wooden pier at low tide."),
            ),
        ],
        ids=["document text", "document page", "audio", "image"],
    )
    def test_the_hits_of_the_agents_that_search_one_source_are_of_that_source(
        self, result, expected
    ):
        """The document, audio and image agents reply with their own fields at
        the top level, not a schema's under ``metadata``."""
        flat = _flatten_search_hit(result.model_dump())
        assert (flat["title"], flat["content_type"], flat["description"]) == expected
        assert flat["text_content"] == expected[2]

    def test_a_document_id_alone_names_no_type(self):
        """Every search result has a ``document_id`` at the top level, whatever
        its source."""
        hit = {"id": "a", "document_id": "a", "score": 1.0, "metadata": {"x": 1}}
        assert _flatten_search_hit(hit) == {**hit, "x": 1}

    def test_hit_without_metadata_returned_unchanged(self):
        hit = {"video_id": "v", "source_url": "s3://b/t/v.mp4", "segment_id": 0}
        assert _flatten_search_hit(hit) is hit


@pytest.mark.unit
@pytest.mark.asyncio
class TestStreamingCapabilityOrdering:
    """A streamed detailed_report request must build a DetailedReportAgent, not a
    SummarizerAgent — detailed_report_agent is registered (config.json) with a
    'text_generation' capability, which the summarization branch also matches."""

    async def test_detailed_report_capabilities_build_report_agent(
        self, dispatcher, monkeypatch
    ):
        class _ReportStub:
            def __init__(self, *a, **k):
                pass

        class _SummaryStub:
            def __init__(self, *a, **k):
                pass

        async def _no_search(*a, **k):
            return {"results": []}

        dispatcher._execute_search_task = _no_search
        entry = MagicMock()
        entry.capabilities = ["detailed_report", "analysis", "text_generation"]
        dispatcher._registry.get_agent = MagicMock(return_value=entry)
        monkeypatch.setattr(
            "cogniverse_agents.detailed_report_agent.DetailedReportAgent", _ReportStub
        )
        monkeypatch.setattr(
            "cogniverse_agents.summarizer_agent.SummarizerAgent", _SummaryStub
        )

        agent, typed_input = await dispatcher.create_streaming_agent(
            "detailed_report_agent", "report on the clip", "acme:acme"
        )
        assert isinstance(agent, _ReportStub)
        assert type(typed_input).__name__ == "DetailedReportInput"


@pytest.mark.unit
@pytest.mark.asyncio
class TestStreamingGroundsBeforeBuildingTheAgent:
    """A streamed answer resolves its grounding first.

    Building an answer agent runs its memory init and a schema-deploying
    artifact read. A turn whose retrieval failed has no answer to stream, so
    that work must not run — and the failure reaches the transport either way.
    """

    @pytest.mark.parametrize(
        "agent_name,capabilities",
        [
            ("summarizer_agent", ["summarization"]),
            ("detailed_report_agent", ["detailed_report", "text_generation"]),
        ],
    )
    async def test_a_failed_grounding_builds_no_answer_agent(
        self, dispatcher, agent_name, capabilities
    ):
        built: list = []

        def _record_build(agent_cls, deps_cls, name, tenant_id):
            built.append(name)
            return object()

        async def _boom(*a, **k):
            raise ConnectionError("embedding service unreachable")

        dispatcher._build_answer_agent = _record_build
        dispatcher._execute_search_task = _boom
        entry = MagicMock()
        entry.capabilities = capabilities
        dispatcher._registry.get_agent = MagicMock(return_value=entry)

        with pytest.raises(AnswerGroundingUnavailable) as failure:
            await dispatcher.create_streaming_agent(agent_name, "q", "acme:acme")

        assert failure.value.tenant_id == "acme:acme"
        assert failure.value.reason == (
            "search failed: ConnectionError('embedding service unreachable')"
        )
        assert built == []


class TestAgentBehaviorConfigWiring:
    """The dispatcher threads per-tenant thinking_enabled / visual_analysis_enabled
    from the persisted AgentConfig into the summarizer / detailed-report Deps.
    Before this, those config fields were persistable but never reached the
    agents (the dispatcher built the Deps with tenant_id only)."""

    def _dispatcher_with_real_config(self):
        from cogniverse_foundation.config.manager import ConfigManager
        from tests.utils.memory_store import InMemoryConfigStore

        store = InMemoryConfigStore()
        store.initialize()
        cm = ConfigManager(store=store)
        dispatcher = AgentDispatcher(
            agent_registry=_registry_mock(),
            config_manager=cm,
            schema_loader=MagicMock(),
        )
        return dispatcher, cm

    def _agent_config(self, name, **behavior):
        from cogniverse_foundation.config.agent_config import (
            AgentConfig,
            DSPyModuleType,
            ModuleConfig,
        )

        return AgentConfig(
            agent_name=name,
            agent_version="1.0.0",
            agent_description="test",
            agent_url="http://x",
            capabilities=["summarization"],
            skills=[],
            module_config=ModuleConfig(
                module_type=DSPyModuleType.PREDICT, signature="S"
            ),
            **behavior,
        )

    def test_per_tenant_toggles_reach_deps_kwargs(self):
        dispatcher, cm = self._dispatcher_with_real_config()
        cm.set_agent_config(
            tenant_id="acme:acme",
            agent_name="summarizer_agent",
            agent_config=self._agent_config(
                "summarizer_agent",
                thinking_enabled=False,
                visual_analysis_enabled=False,
            ),
        )

        kwargs = dispatcher._agent_behavior_kwargs("acme:acme", "summarizer_agent")
        assert kwargs == {
            "thinking_enabled": False,
            "visual_analysis_enabled": False,
        }

    def test_no_per_tenant_config_yields_defaults(self):
        dispatcher, _ = self._dispatcher_with_real_config()
        # No config set → empty kwargs so the Deps field defaults (True) apply.
        assert (
            dispatcher._agent_behavior_kwargs("acme:acme", "detailed_report_agent")
            == {}
        )

    @pytest.mark.asyncio
    async def test_dispatch_threads_persisted_toggles_into_summarizer_deps(
        self, monkeypatch
    ):
        """Dispatch-level pin: the persisted per-tenant toggles must land in
        the CONSTRUCTED SummarizerDeps — dropping the kwargs splat at the
        construction site would keep the helper test green while every
        dispatch silently used the Deps defaults."""
        from unittest.mock import AsyncMock

        dispatcher, cm = self._dispatcher_with_real_config()
        cm.set_agent_config(
            tenant_id="acme:acme",
            agent_name="summarizer_agent",
            agent_config=self._agent_config(
                "summarizer_agent",
                thinking_enabled=False,
                visual_analysis_enabled=False,
            ),
        )
        entry = MagicMock()
        entry.capabilities = ["summarization"]
        dispatcher._registry.get_agent.return_value = entry

        captured = {}

        class _CapturingSummarizer:
            def __init__(self, deps, config_manager=None):
                captured["deps"] = deps

        monkeypatch.setattr(
            "cogniverse_agents.summarizer_agent.SummarizerAgent",
            _CapturingSummarizer,
        )
        monkeypatch.setattr(
            dispatcher,
            "_resolve_answer_search_results",
            AsyncMock(return_value=AnswerGrounding(hits=[], state=GROUNDING_SEARCHED)),
        )

        agent, typed_input = await dispatcher.create_streaming_agent(
            "summarizer_agent", "summarize the clips", "acme:acme"
        )

        assert isinstance(agent, _CapturingSummarizer)
        assert captured["deps"].thinking_enabled is False
        assert captured["deps"].visual_analysis_enabled is False
        assert captured["deps"].tenant_id == "acme:acme"

    def _dispatcher_over_failing_store(self):
        """A dispatcher whose config store refuses reads while ``down`` is
        set, holding a persisted summarizer config with both toggles off."""
        from cogniverse_foundation.config.manager import ConfigManager
        from cogniverse_sdk.interfaces.config_store import ConfigStoreUnavailableError
        from tests.utils.memory_store import InMemoryConfigStore

        state = {"down": False}

        class _FailingStore(InMemoryConfigStore):
            def get_config(self, *args, **kwargs):
                if state["down"]:
                    raise ConfigStoreUnavailableError("config store did not answer")
                return super().get_config(*args, **kwargs)

        store = _FailingStore()
        store.initialize()
        cm = ConfigManager(store=store)
        cm.set_agent_config(
            tenant_id="acme:acme",
            agent_name="summarizer_agent",
            agent_config=self._agent_config(
                "summarizer_agent",
                thinking_enabled=False,
                visual_analysis_enabled=False,
            ),
        )
        dispatcher = AgentDispatcher(
            agent_registry=_registry_mock(),
            config_manager=cm,
            schema_loader=MagicMock(),
        )
        return dispatcher, state

    def test_an_unreadable_config_raises_and_is_read_again(self):
        """A failed read must not build the agent with the Deps defaults in
        place of the tenant's toggles: it raises, and once the store answers
        the toggles are read."""
        from cogniverse_sdk.interfaces.config_store import ConfigStoreUnavailableError

        dispatcher, state = self._dispatcher_over_failing_store()
        state["down"] = True

        with pytest.raises(ConfigStoreUnavailableError) as caught:
            dispatcher._agent_behavior_kwargs("acme:acme", "summarizer_agent")
        assert str(caught.value) == "config store did not answer"

        state["down"] = False
        assert dispatcher._agent_behavior_kwargs("acme:acme", "summarizer_agent") == {
            "thinking_enabled": False,
            "visual_analysis_enabled": False,
        }

    @pytest.mark.asyncio
    async def test_dispatch_over_an_unreadable_config_builds_no_agent(
        self, monkeypatch
    ):
        from cogniverse_sdk.interfaces.config_store import ConfigStoreUnavailableError

        dispatcher, state = self._dispatcher_over_failing_store()
        entry = MagicMock()
        entry.capabilities = ["summarization"]
        dispatcher._registry.get_agent.return_value = entry
        built = []

        class _CapturingSummarizer:
            def __init__(self, deps, config_manager=None):
                built.append(deps)

        monkeypatch.setattr(
            "cogniverse_agents.summarizer_agent.SummarizerAgent",
            _CapturingSummarizer,
        )
        monkeypatch.setattr(
            dispatcher,
            "_resolve_answer_search_results",
            AsyncMock(return_value=AnswerGrounding(hits=[], state=GROUNDING_SEARCHED)),
        )
        state["down"] = True

        with pytest.raises(ConfigStoreUnavailableError):
            await dispatcher.create_streaming_agent(
                "summarizer_agent", "summarize the clips", "acme:acme"
            )
        assert built == []


@pytest.mark.unit
@pytest.mark.asyncio
class TestGatewayTopKForwarding:
    """A caller's top_k must reach the downstream agent through the gateway
    routing branch. It was dropped there — _execute_gateway_task read
    context['top_k'] (a key nobody writes) and defaulted to 10, so a request
    for 100 results was silently capped at 10."""

    async def test_dispatch_forwards_top_k_through_gateway_branch(self, dispatcher):
        from cogniverse_agents.gateway_agent import GatewayOutput

        d = dispatcher
        gateway_agent = MagicMock()
        gateway_agent.capabilities = {"gateway"}
        d._registry.get_agent.return_value = gateway_agent

        d.consult_egress_policy = lambda *a, **k: None
        d._verify_egress = lambda *a, **k: None
        d._get_rail_chains = lambda tenant_id: None
        d._spawn_background = lambda coro: coro.close()

        routed = GatewayOutput(
            query="find every matching clip",
            complexity="simple",
            routed_to="search_agent",
            modality="video",
            generation_type="raw_results",
            confidence=0.9,
            fast_path_confidence_threshold=0.4,
            gliner_threshold=0.3,
            reasoning="keyword route",
        )

        class _GW(RealGatewayAgent):
            def __init__(self):
                self.telemetry_manager = None
                self._input_rails = None
                self._output_rails = None

            async def _process_impl(self, _input):
                return routed

        async def _build_gw(_tenant_id):
            return _GW()

        d._get_or_build_gateway_agent = _build_gw

        seen = {}

        async def _downstream(
            agent_name,
            query,
            tenant_id,
            top_k,
            conversation_history,
            enrichment=None,
            image_b64=None,
            agent=None,
            context=None,
            modality=None,
        ):
            seen["top_k"] = top_k
            seen["agent_name"] = agent_name
            seen["modality"] = modality
            return {"status": "success", "message": "ok"}

        d._execute_downstream_agent = _downstream

        await d.dispatch(
            agent_name="gateway_agent",
            query="find every matching clip",
            context={"tenant_id": "acme:acme"},
            top_k=37,
        )

        assert seen["agent_name"] == "search_agent"
        assert seen["top_k"] == 37  # not the dropped default of 10
        assert seen["modality"] == "video"


def _shipped_endpoint(agent_name: str) -> AgentEndpoint:
    """``agent_name`` as configs/config.json registers it."""
    entry = json.loads(Path("configs/config.json").read_text())["agents"][agent_name]
    return AgentEndpoint(
        name=agent_name,
        url=entry["url"],
        capabilities=list(entry["capabilities"]),
        modalities=list(entry.get("modalities", [])),
    )


@pytest.mark.unit
@pytest.mark.asyncio
class TestHistoryRewriteOnModalityBranches:
    """The image/audio/document/deep-research branches must resolve an
    anaphoric follow-up against conversation history — they dropped it before,
    so "more of those" searched for the literal words, not the prior entity."""

    async def _run_branch(self, dispatcher, agent_name, exec_attr):
        d = dispatcher
        d._registry.get_agent.return_value = _shipped_endpoint(agent_name)
        d._spawn_background = lambda coro: coro.close()

        async def _fake_rewrite(query, history):
            return f"resolved:{query}:from:{history[-1]['content']}"

        d._rewrite_query_with_history = _fake_rewrite

        seen = {}

        async def _exec(query, tenant_id, top_k, image_b64=None):
            seen["query"] = query
            return {"status": "success", "message": "ok"}

        setattr(d, exec_attr, _exec)

        await d.dispatch(
            agent_name=agent_name,
            query="more of those",
            context={
                "tenant_id": "acme:acme",
                "conversation_history": [{"role": "user", "content": "cats"}],
            },
        )
        return seen

    async def test_image_branch_rewrites_query_with_history(self, dispatcher):
        seen = await self._run_branch(
            dispatcher, "image_search_agent", "_execute_image_search_task"
        )
        assert seen["query"] == "resolved:more of those:from:cats"

    async def test_audio_branch_rewrites_query_with_history(self, dispatcher):
        seen = await self._run_branch(
            dispatcher, "audio_analysis_agent", "_execute_audio_search_task"
        )
        assert seen["query"] == "resolved:more of those:from:cats"

    async def test_document_branch_rewrites_query_with_history(self, dispatcher):
        seen = await self._run_branch(
            dispatcher, "document_agent", "_execute_document_search_task"
        )
        assert seen["query"] == "resolved:more of those:from:cats"

    async def test_no_history_leaves_query_unchanged(self, dispatcher):
        d = dispatcher
        d._registry.get_agent.return_value = _shipped_endpoint("image_search_agent")
        d._spawn_background = lambda coro: coro.close()

        async def _fail_rewrite(query, history):
            raise AssertionError("must not rewrite when there is no history")

        d._rewrite_query_with_history = _fail_rewrite
        seen = {}

        async def _img(query, tenant_id, top_k, image_b64=None):
            seen["query"] = query
            return {"status": "success", "message": "ok"}

        d._execute_image_search_task = _img
        await d.dispatch(
            agent_name="image_search_agent",
            query="find cats",
            context={"tenant_id": "acme:acme"},
        )
        assert seen["query"] == "find cats"

    async def test_downstream_agent_threads_enrichment_to_search(self, dispatcher):
        """The router's enrichment (entities, enhanced_query, ...) must reach
        the search task through _execute_downstream_agent, not be dropped."""
        d = dispatcher
        agent = MagicMock()
        agent.capabilities = {"search"}
        d._registry.get_agent.return_value = agent

        seen = {}

        async def _search(
            query,
            tenant_id,
            top_k,
            conversation_history=None,
            enrichment=None,
            context=None,
            modality="video",
            agent_name="search_agent",
        ):
            seen["enrichment"] = enrichment
            seen["modality"] = modality
            seen["agent_name"] = agent_name
            return {"status": "success", "message": "ok"}

        d._execute_search_task = _search
        enrichment = {"entities": ["cats"], "enhanced_query": "cats playing"}

        await d._execute_downstream_agent(
            agent_name="search_agent",
            query="q",
            tenant_id="acme:acme",
            enrichment=enrichment,
        )
        assert seen["enrichment"] == enrichment
        assert seen["modality"] == "video"
        assert seen["agent_name"] == "search_agent"


@pytest.mark.unit
@pytest.mark.asyncio
class TestDownstreamDispatchThreadsRequestContext:
    """The gateway "simple" path routes through ``_execute_downstream_agent``.
    It must pass the request context to the execution tasks: the canary/variant
    artefact overlay travels in ``context["_artefact_overlay"]`` and threaded
    ``context["search_results"]`` ground the answer agents. Dropping the
    context makes both silently no-op for every gateway-routed request while
    direct ``/agents/{name}/process`` dispatch still applies them.
    """

    async def test_overlay_reaches_search_agent_via_downstream_dispatch(
        self, dispatcher, monkeypatch
    ):
        fake_config = MagicMock()
        fake_config.get = _fake_config_get(_SHIPPED_ACTIVE_PROFILE)
        monkeypatch.setattr(
            "cogniverse_foundation.config.utils.get_config",
            lambda **kwargs: fake_config,
        )
        stub = _SearchAgentStub(_SHIPPED_ACTIVE_PROFILE)
        dispatcher._get_search_agent = lambda profile, tenant_id: stub
        dispatcher.consult_egress_policy = lambda *a, **k: None
        dispatcher._verify_egress = lambda *a, **k: None
        dispatcher._registry.get_agent = lambda name: SimpleNamespace(
            capabilities=["search"]
        )

        overlay = {
            "prompts": {"query_enhancement": "canary prompt"},
            "served_from": "canary",
            "version": 7,
            "variant_id": "v-canary-7",
        }
        try:
            await dispatcher._execute_downstream_agent(
                agent_name="search_agent",
                query="robots",
                tenant_id="acme:acme",
                top_k=5,
                context={"_artefact_overlay": overlay},
            )
            # Real MemoryAwareMixin state, set by the real
            # _apply_artefact_overlay inside the real _execute_search_task.
            assert stub.get_dispatched_artefact() is overlay
        finally:
            stub.set_dispatched_artefact(None)

    async def test_downstream_report_dispatch_threads_request_context(self, dispatcher):
        captured = {}

        async def _spy(query, tenant_id, context=None, on_part=None):
            captured.update(context=context, on_part=on_part)
            return {"status": "success", "agent": "detailed_report_agent"}

        dispatcher._execute_detailed_report_task = _spy
        dispatcher._registry.get_agent = lambda name: SimpleNamespace(
            capabilities=["detailed_report"]
        )
        ctx = {"search_results": [_s3_hit(9)], "_artefact_overlay": None}
        await dispatcher._execute_downstream_agent(
            agent_name="detailed_report_agent",
            query="q",
            tenant_id="acme:acme",
            context=ctx,
            on_report_part=print,
        )
        assert captured == {"context": ctx, "on_part": print}
        assert captured["context"] is ctx


@pytest.mark.unit
@pytest.mark.asyncio
class TestStreamingInputCarriesContext:
    """create_streaming_agent must build the same typed input from context
    that the non-streaming dispatch builds. The search and coding
    branches constructed inputs from query and tenant_id only,
    so a streamed request lost top_k, enrichment, codebase_path,
    max_iterations, language, session_id, conversation_history and the
    gateway-shaped modality hints its caller threaded through context."""

    async def test_streaming_search_input_carries_context_fields(
        self, dispatcher, monkeypatch
    ):
        d = dispatcher
        d._registry.get_agent.return_value = SimpleNamespace(capabilities=["search"])

        class _StubSearchAgent:
            def __init__(self, *args, **kwargs):
                pass

        monkeypatch.setattr(
            "cogniverse_agents.search_agent.SearchAgent", _StubSearchAgent
        )

        agent, typed_input = await d.create_streaming_agent(
            "search_agent",
            "find the demo",
            "acme:acme",
            context={
                "top_k": 25,
                "enhanced_query": "find the product demo",
                "entities": [{"text": "demo", "label": "PRODUCT"}],
                "relationships": [
                    {"subject": "demo", "relation": "shows", "object": "product"}
                ],
                "query_variants": [{"query": "product demo video"}],
                "profiles": ["video_embeddinggemma2_sv_chunk_30s"],
            },
        )

        assert isinstance(agent, _StubSearchAgent)
        assert typed_input.query == "find the demo"
        assert typed_input.tenant_id == "acme:acme"
        assert typed_input.top_k == 25
        assert typed_input.enhanced_query == "find the product demo"
        assert typed_input.entities == [{"text": "demo", "label": "PRODUCT"}]
        assert typed_input.relationships == [
            {"subject": "demo", "relation": "shows", "object": "product"}
        ]
        assert typed_input.query_variants == [{"query": "product demo video"}]
        assert typed_input.profiles == ["video_embeddinggemma2_sv_chunk_30s"]

    async def test_streaming_coding_input_carries_context_fields(
        self, dispatcher, monkeypatch
    ):
        d = dispatcher
        d._registry.get_agent.return_value = SimpleNamespace(capabilities=["coding"])

        class _StubCodingAgent:
            def __init__(self, *args, **kwargs):
                pass

        monkeypatch.setattr(
            "cogniverse_agents.coding_agent.CodingAgent", _StubCodingAgent
        )
        monkeypatch.setattr(
            "cogniverse_foundation.config.utils.get_config",
            lambda tenant_id=None, config_manager=None: MagicMock(),
        )
        monkeypatch.setattr(
            "cogniverse_foundation.config.semantic_router.create_routed_lm",
            lambda *args, **kwargs: MagicMock(),
        )
        monkeypatch.setattr(
            "cogniverse_foundation.config.semantic_router.resolve_semantic_router_config",
            lambda *args, **kwargs: MagicMock(),
        )

        agent, typed_input = await d.create_streaming_agent(
            "coding_agent",
            "add a retry helper",
            "acme:acme",
            context={
                "codebase_path": "/repo/svc",
                "max_iterations": 9,
                "language": "go",
            },
        )

        assert isinstance(agent, _StubCodingAgent)
        assert typed_input.task == "add a retry helper"
        assert typed_input.tenant_id == "acme:acme"
        assert typed_input.codebase_path == "/repo/svc"
        assert typed_input.max_iterations == 9
        assert typed_input.language == "go"


class _RecordingSearchAgent:
    """Stands in for SearchAgent; records every build and the deps it got."""

    builds: list = []
    build_delay_s = 0.0

    def __init__(self, *, deps, schema_loader, config_manager):
        time.sleep(self.build_delay_s)
        self.deps = deps
        type(self).builds.append((deps.tenant_id, deps.profile))


@pytest.mark.unit
@pytest.mark.asyncio
class TestStreamingSearchResolvesTheSelectedProfile:
    """Streaming and A2A search reach create_streaming_agent, which must pick
    the profile the non-streaming search does: the requested one, else the
    tenant's default through resolve_default_profile, else refuse. It built a
    SearchAgent with no profile, which fell back to a hard-coded visual
    profile on a composition that selects none."""

    @pytest.fixture
    def search_dispatcher(self, dispatcher, monkeypatch):
        dispatcher._registry.get_agent.return_value = SimpleNamespace(
            capabilities=["search"]
        )
        _RecordingSearchAgent.builds = []
        _RecordingSearchAgent.build_delay_s = 0.0
        monkeypatch.setattr(
            "cogniverse_agents.search_agent.SearchAgent", _RecordingSearchAgent
        )
        return dispatcher

    @staticmethod
    def _tenant_config(monkeypatch, config):
        monkeypatch.setattr(
            "cogniverse_foundation.config.utils.get_config",
            lambda tenant_id=None, config_manager=None: config,
        )

    async def test_no_selected_default_is_refused_before_any_agent_is_built(
        self, search_dispatcher, monkeypatch
    ):
        self._tenant_config(
            monkeypatch,
            {
                "backend": {
                    "default_profiles": {},
                    "profiles": {
                        "video_embeddinggemma2_sv_chunk_30s": {"type": "video"}
                    },
                }
            },
        )

        with pytest.raises(ValueError) as refusal:
            await search_dispatcher.create_streaming_agent(
                "search_agent", "find the demo", "acme:acme"
            )

        assert str(refusal.value) == (
            "No profile specified on the request and tenant 'acme:acme' has no "
            "configured default video profile."
        )
        assert _RecordingSearchAgent.builds == []

    async def test_the_a2a_stream_refuses_with_the_same_message(
        self, search_dispatcher, monkeypatch
    ):
        from cogniverse_runtime.a2a_executor import stream_agent_events

        self._tenant_config(monkeypatch, {"backend": {"default_profiles": {}}})

        with pytest.raises(ValueError) as refusal:
            async for _event in stream_agent_events(
                search_dispatcher, "search_agent", "find the demo", "acme:acme"
            ):
                pass

        assert str(refusal.value) == (
            "No profile specified on the request and tenant 'acme:acme' has no "
            "configured default video profile."
        )
        assert _RecordingSearchAgent.builds == []

    async def test_the_tenant_selected_default_is_the_searched_profile(
        self, search_dispatcher, monkeypatch
    ):
        self._tenant_config(
            monkeypatch,
            {
                "backend": {
                    "default_profiles": {
                        "video": {"profile": "video_embeddinggemma2_sv_chunk_6s"}
                    }
                },
                "active_video_profile": "video_embeddinggemma2_sv_chunk_30s",
            },
        )

        agent, typed_input = await search_dispatcher.create_streaming_agent(
            "search_agent", "find the demo", "acme:acme"
        )

        assert agent.deps.profile == "video_embeddinggemma2_sv_chunk_6s"
        assert _RecordingSearchAgent.builds == [
            ("acme:acme", "video_embeddinggemma2_sv_chunk_6s")
        ]
        assert typed_input.query == "find the demo"

    async def test_a_requested_profile_wins_over_the_default(
        self, search_dispatcher, monkeypatch
    ):
        self._tenant_config(
            monkeypatch,
            {"active_video_profile": "video_embeddinggemma2_sv_chunk_30s"},
        )

        agent, typed_input = await search_dispatcher.create_streaming_agent(
            "search_agent",
            "find the demo",
            "acme:acme",
            context={"profiles": ["video_embeddinggemma2_sv_chunk_6s"]},
        )

        assert agent.deps.profile == "video_embeddinggemma2_sv_chunk_6s"
        assert typed_input.profiles == ["video_embeddinggemma2_sv_chunk_6s"]

    async def test_concurrent_streams_share_one_agent_per_tenant_profile(
        self, search_dispatcher, monkeypatch
    ):
        self._tenant_config(
            monkeypatch,
            {"active_video_profile": "video_embeddinggemma2_sv_chunk_30s"},
        )
        _RecordingSearchAgent.build_delay_s = 0.05

        results = await asyncio.gather(
            *(
                search_dispatcher.create_streaming_agent(
                    "search_agent", f"q{i}", tenant
                )
                for i in range(8)
                for tenant in ("acme:acme", "globex:globex")
            )
        )

        agents = {
            tenant: {
                id(agent)
                for (agent, typed_input) in results
                if typed_input.tenant_id == tenant
            }
            for tenant in ("acme:acme", "globex:globex")
        }
        assert sorted(_RecordingSearchAgent.builds) == [
            ("acme:acme", "video_embeddinggemma2_sv_chunk_30s"),
            ("globex:globex", "video_embeddinggemma2_sv_chunk_30s"),
        ]
        assert [len(ids) for ids in agents.values()] == [1, 1]
        assert agents["acme:acme"] != agents["globex:globex"]

    async def test_a_config_outage_fails_the_stream_instead_of_guessing(
        self, search_dispatcher, monkeypatch
    ):
        def _down(tenant_id=None, config_manager=None):
            raise ConnectionError("config store unreachable")

        monkeypatch.setattr("cogniverse_foundation.config.utils.get_config", _down)

        with pytest.raises(ConnectionError, match="^config store unreachable$"):
            await search_dispatcher.create_streaming_agent(
                "search_agent", "find the demo", "acme:acme"
            )

        assert _RecordingSearchAgent.builds == []


@pytest.mark.unit
@pytest.mark.asyncio
class TestRlmThreadsIntoTypedInputs:
    """A planned step's RLM promotion stamps ``rlm`` on the sub-agent
    payload; each promotable execution seam must feed context["rlm"] into
    the typed input, or the promoted flag dies between the HTTP boundary
    and the agent and RLM synthesis never activates."""

    _RLM = {"enabled": True, "auto_detect": True, "context_threshold": 50_000}

    def _expected_options(self):
        from cogniverse_core.agents.rlm_options import RLMOptions

        return RLMOptions(enabled=True, auto_detect=True, context_threshold=50_000)

    async def test_search_task_threads_rlm_into_input(self, dispatcher, monkeypatch):
        fake_config = MagicMock()
        fake_config.get = _fake_config_get(_SHIPPED_ACTIVE_PROFILE)
        monkeypatch.setattr(
            "cogniverse_foundation.config.utils.get_config",
            lambda **kwargs: fake_config,
        )
        captured = {}

        class _CapturingSearchStub(_SearchAgentStub):
            async def _process_impl(self, inp):
                captured["input"] = inp
                return await super()._process_impl(inp)

        dispatcher._get_search_agent = lambda profile, tenant_id: _CapturingSearchStub(
            profile
        )
        dispatcher.consult_egress_policy = lambda *a, **k: None
        dispatcher._verify_egress = lambda *a, **k: None

        await dispatcher._execute_search_task(
            "robots", "acme:acme", 5, context={"rlm": dict(self._RLM)}
        )

        assert captured["input"].rlm == self._expected_options()

    async def test_coding_task_threads_rlm_into_input(self, dispatcher, monkeypatch):
        from cogniverse_agents.coding_agent import CodingOutput

        captured = {}

        class _StubCodingAgent:
            def __init__(self, *args, **kwargs):
                pass

            async def process(self, input):
                captured["input"] = input
                return CodingOutput(summary="Retry helper configured")

        monkeypatch.setattr(
            "cogniverse_agents.coding_agent.CodingAgent", _StubCodingAgent
        )
        monkeypatch.setattr(
            "cogniverse_foundation.config.utils.get_config",
            lambda **kwargs: MagicMock(),
        )
        monkeypatch.setattr(
            "cogniverse_foundation.config.semantic_router.create_routed_lm",
            lambda *args, **kwargs: MagicMock(),
        )
        monkeypatch.setattr(
            "cogniverse_foundation.config.semantic_router.resolve_semantic_router_config",
            lambda *args, **kwargs: MagicMock(),
        )
        dispatcher._init_agent_memory = lambda *args, **kwargs: None

        result = await dispatcher._execute_coding_task(
            "add a retry helper", "acme:acme", context={"rlm": dict(self._RLM)}
        )

        assert captured["input"].rlm == self._expected_options()
        assert result["status"] == "success"
        assert result["result"]["summary"] == "Retry helper configured"

    async def test_deep_research_task_threads_rlm_into_input(
        self, dispatcher, monkeypatch
    ):
        captured = {}

        class _StubResearchAgent:
            def __init__(self, *args, **kwargs):
                pass

            async def process(self, input):
                captured["input"] = input
                return SimpleNamespace(model_dump=lambda: {"ok": True})

        monkeypatch.setattr(
            "cogniverse_agents.deep_research_agent.DeepResearchAgent",
            _StubResearchAgent,
        )
        dispatcher._init_agent_memory = lambda *args, **kwargs: None

        await dispatcher._execute_deep_research_task(
            "trace the supply chain", "acme:acme", context={"rlm": dict(self._RLM)}
        )

        assert captured["input"].rlm == self._expected_options()


@pytest.mark.unit
class TestTypedInputFromContext:
    """Every context key naming a declared input field reaches the agent."""

    def test_search_input_modality_rrf_k_and_dates_reachable(self):
        from cogniverse_agents.search_agent import SearchInput
        from cogniverse_runtime.agent_dispatcher import typed_input_from_context

        typed = typed_input_from_context(
            SearchInput,
            query="robots",
            tenant_id="acme:prod",
            context={
                "query": "context copy must lose",
                "tenant_id": "evil:tenant",
                "modality": "image",
                "rrf_k": 30,
                "start_date": "2026-01-01",
                "end_date": "2026-02-01",
                "top_k": 25,
                "profiles": ["image_embeddinggemma2_sv"],
                "unknown_key": "dropped",
            },
        )
        assert typed == SearchInput(
            query="robots",
            tenant_id="acme:prod",
            modality="image",
            rrf_k=30,
            start_date="2026-01-01",
            end_date="2026-02-01",
            top_k=25,
            profiles=["image_embeddinggemma2_sv"],
        )

    def test_summarizer_summary_type_reachable_and_defaults(self):
        from cogniverse_agents.summarizer_agent import SummarizerInput
        from cogniverse_runtime.agent_dispatcher import typed_input_from_context

        typed = typed_input_from_context(
            SummarizerInput,
            query="q",
            tenant_id="t:t",
            context={"summary_type": "bullet_points"},
            search_results=[{"video_id": "v1"}],
        )
        assert typed.summary_type == "bullet_points"
        assert typed.search_results == [{"video_id": "v1"}]

        defaulted = typed_input_from_context(
            SummarizerInput, query="q", tenant_id="t:t", context={}
        )
        assert defaulted.summary_type == "comprehensive"

    def test_detailed_report_rlm_and_enrichment_reachable(self):
        from cogniverse_agents.detailed_report_agent import DetailedReportInput
        from cogniverse_core.agents.rlm_options import RLMOptions
        from cogniverse_runtime.agent_dispatcher import typed_input_from_context

        typed = typed_input_from_context(
            DetailedReportInput,
            query="q",
            tenant_id="t:t",
            context={
                "rlm": {
                    "enabled": True,
                    "auto_detect": True,
                    "context_threshold": 50000,
                },
                "entities": [{"text": "GPU"}],
                "relationships": [{"subject": "a", "object": "b"}],
                "enhanced_query": "better q",
                "report_type": "technical",
            },
            search_results=[{"video_id": "v1"}],
        )
        assert typed.rlm == RLMOptions(
            enabled=True, auto_detect=True, context_threshold=50000
        )
        assert typed.entities == [{"text": "GPU"}]
        assert typed.relationships == [{"subject": "a", "object": "b"}]
        assert typed.enhanced_query == "better q"
        assert typed.report_type == "technical"
        assert typed.search_results == [{"video_id": "v1"}]

    def test_coding_input_built_via_task_override(self):
        from cogniverse_agents.coding_agent import CodingInput
        from cogniverse_runtime.agent_dispatcher import typed_input_from_context

        typed = typed_input_from_context(
            CodingInput,
            query="fix the bug",
            tenant_id="t:t",
            context={"codebase_path": "/repo", "max_iterations": 3, "language": "go"},
            task="fix the bug",
        )
        assert typed == CodingInput(
            task="fix the bug",
            tenant_id="t:t",
            codebase_path="/repo",
            max_iterations=3,
            language="go",
        )

    def test_profiles_context_key_fills_available_profiles(self):
        from cogniverse_agents.profile_selection_agent import ProfileSelectionInput
        from cogniverse_runtime.agent_dispatcher import typed_input_from_context

        typed = typed_input_from_context(
            ProfileSelectionInput,
            query="q",
            tenant_id="t:t",
            context={"profiles": ["p1", "p2"]},
        )
        assert typed.available_profiles == ["p1", "p2"]

    def test_none_context_values_fall_to_model_defaults(self):
        from cogniverse_agents.summarizer_agent import SummarizerInput
        from cogniverse_runtime.agent_dispatcher import typed_input_from_context

        typed = typed_input_from_context(
            SummarizerInput,
            query="q",
            tenant_id="t:t",
            context={"summary_type": None, "enhanced_query": None},
        )
        assert typed.summary_type == "comprehensive"
        assert typed.enhanced_query is None


class _ProcessCaptureReportAgent:
    """Stands in for DetailedReportAgent, capturing the typed input process()
    receives and returning a real DetailedReportOutput."""

    captured = {}

    def __init__(self, *args, **kwargs):
        pass

    async def process(self, typed_input):
        from cogniverse_agents.detailed_report_agent import DetailedReportOutput

        _ProcessCaptureReportAgent.captured["input"] = typed_input
        return DetailedReportOutput(executive_summary="ES from process")


@pytest.mark.unit
@pytest.mark.asyncio
class TestDetailedReportDispatchThroughProcess:
    """The dispatch task must go through process() (spans, rails, memory
    enrichment, RLM synthesis), not the bare generate_report() bypass, and the
    context must reach the typed input."""

    async def test_task_calls_process_with_context_derived_input(
        self, dispatcher, monkeypatch
    ):
        from cogniverse_agents.detailed_report_agent import DetailedReportInput
        from cogniverse_core.agents.rlm_options import RLMOptions

        hits = [_s3_hit(7)]

        async def _search(query, tenant_id, top_k, **kw):
            return {"results": hits}

        dispatcher._execute_search_task = _search
        dispatcher._init_agent_memory = lambda *a, **k: None
        dispatcher._apply_artefact_overlay = lambda *a, **k: None
        _ProcessCaptureReportAgent.captured = {}
        monkeypatch.setattr(
            "cogniverse_agents.detailed_report_agent.DetailedReportAgent",
            _ProcessCaptureReportAgent,
        )

        result = await dispatcher._execute_detailed_report_task(
            "q",
            "acme:acme",
            context={
                "rlm": {"enabled": True, "auto_detect": True},
                "enhanced_query": "better q",
            },
        )

        typed = _ProcessCaptureReportAgent.captured["input"]
        assert isinstance(typed, DetailedReportInput)
        assert typed.tenant_id == "acme:acme"
        assert typed.rlm == RLMOptions(enabled=True, auto_detect=True)
        assert typed.enhanced_query == "better q"
        assert typed.search_results == [_flatten_search_hit(h) for h in hits]
        assert result["status"] == "success"
        assert result["result"]["executive_summary"] == "ES from process"


@pytest.mark.unit
@pytest.mark.asyncio
class TestSummaryTypeReachableFromContext:
    async def test_summarization_task_threads_summary_type(
        self, dispatcher, monkeypatch
    ):
        async def _search(*a, **k):
            return {"results": []}

        dispatcher._execute_search_task = _search
        dispatcher._init_agent_memory = lambda *a, **k: None
        dispatcher.consult_egress_policy = lambda *a, **k: None
        dispatcher._verify_egress = lambda *a, **k: None
        dispatcher._apply_artefact_overlay = lambda *a, **k: None
        _CaptureAgent.captured = {}
        monkeypatch.setattr(
            "cogniverse_agents.summarizer_agent.SummarizerAgent", _CaptureAgent
        )
        await dispatcher._execute_summarization_task(
            "q", "acme:acme", context={"summary_type": "brief"}
        )
        assert _CaptureAgent.captured["request"].summary_type == "brief"

    async def test_summarization_task_defaults_to_comprehensive(
        self, dispatcher, monkeypatch
    ):
        async def _search(*a, **k):
            return {"results": []}

        dispatcher._execute_search_task = _search
        dispatcher._init_agent_memory = lambda *a, **k: None
        dispatcher.consult_egress_policy = lambda *a, **k: None
        dispatcher._verify_egress = lambda *a, **k: None
        dispatcher._apply_artefact_overlay = lambda *a, **k: None
        _CaptureAgent.captured = {}
        monkeypatch.setattr(
            "cogniverse_agents.summarizer_agent.SummarizerAgent", _CaptureAgent
        )
        await dispatcher._execute_summarization_task("q", "acme:acme")
        assert _CaptureAgent.captured["request"].summary_type == "comprehensive"


@pytest.mark.unit
@pytest.mark.asyncio
class TestStreamingInputsDeriveFromContext:
    async def test_streaming_search_input_gets_modality_dates_rrf_k(
        self, dispatcher, monkeypatch
    ):
        entry = MagicMock()
        entry.capabilities = ["search"]
        dispatcher._registry.get_agent = MagicMock(return_value=entry)

        class _SearchStub:
            def __init__(self, *a, **k):
                pass

        monkeypatch.setattr("cogniverse_agents.search_agent.SearchAgent", _SearchStub)

        agent, typed_input = await dispatcher.create_streaming_agent(
            "search_agent",
            "robots",
            "acme:acme",
            context={
                "modality": "image",
                "rrf_k": 30,
                "start_date": "2026-01-01",
                "end_date": "2026-02-01",
                "top_k": 7,
            },
        )
        assert typed_input.modality == "image"
        assert typed_input.rrf_k == 30
        assert typed_input.start_date == "2026-01-01"
        assert typed_input.end_date == "2026-02-01"
        assert typed_input.top_k == 7
        assert typed_input.tenant_id == "acme:acme"

    async def test_streaming_summarizer_input_gets_summary_type(
        self, dispatcher, monkeypatch
    ):
        async def _no_search(*a, **k):
            return {"results": []}

        dispatcher._execute_search_task = _no_search
        entry = MagicMock()
        entry.capabilities = ["summarization"]
        dispatcher._registry.get_agent = MagicMock(return_value=entry)

        class _SummaryStub:
            def __init__(self, *a, **k):
                pass

        monkeypatch.setattr(
            "cogniverse_agents.summarizer_agent.SummarizerAgent", _SummaryStub
        )

        agent, typed_input = await dispatcher.create_streaming_agent(
            "summarizer_agent",
            "sum it up",
            "acme:acme",
            context={"summary_type": "bullet_points"},
        )
        assert typed_input.summary_type == "bullet_points"

        agent, defaulted = await dispatcher.create_streaming_agent(
            "summarizer_agent", "sum it up", "acme:acme"
        )
        assert defaulted.summary_type == "comprehensive"


def _document_profiles():
    return {
        name: _SHIPPED_PROFILES[name] for name in _profile_names_of_type("document")
    }


def _video_profiles():
    return {name: _SHIPPED_PROFILES[name] for name in _profile_names_of_type("video")}


@pytest.mark.unit
@pytest.mark.asyncio
class TestGroundingFollowsTenantServableProfiles:
    """Grounding searches the profiles the tenant serves for the routed
    modality. Reading the system-level ``active_video_profile`` grounded every
    answer in a video profile, so a tenant that ingested only documents got
    zero hits and the answer LLM replied that no content was provided."""

    @staticmethod
    def _dispatcher(profiles=None, service_urls=None, deployed=None):
        return AgentDispatcher(
            agent_registry=_registry_mock(),
            config_manager=_config_manager(
                profiles=profiles, service_urls=service_urls, deployed=deployed
            ),
            schema_loader=MagicMock(),
        )

    @staticmethod
    def _record_search(dispatcher, results):
        captured = {}

        async def _search(query, tenant_id, top_k, **kwargs):
            captured["profiles"] = kwargs["enrichment"]["profiles"]
            captured["top_k"] = top_k
            return {"results": results}

        dispatcher._execute_search_task = _search
        return captured

    async def test_document_only_tenant_searches_its_document_profiles(self):
        dispatcher = self._dispatcher(profiles=_document_profiles())
        captured = self._record_search(dispatcher, [_s3_hit(1)])

        out = await dispatcher._resolve_answer_search_results(
            "summarize the documents about robotics", "acme:acme", None, top_k=10
        )

        assert captured["profiles"] == _profile_names_of_type("document")
        assert captured["top_k"] == 10
        assert out.state == GROUNDING_SEARCHED
        assert out.modalities == ("document",)
        assert out.profiles == tuple(_profile_names_of_type("document"))
        assert out.hits == [_flatten_search_hit(_s3_hit(1))]

    async def test_document_only_tenant_reports_no_video_profile(self):
        dispatcher = self._dispatcher(profiles=_document_profiles())
        captured = self._record_search(dispatcher, [_s3_hit(1)])

        out = await dispatcher._resolve_answer_search_results(
            "summarize the videos about robotics", "acme:acme", None, top_k=10
        )

        assert captured == {}
        assert out.state == GROUNDING_NO_PROFILE_FOR_MODALITY
        assert out.nothing_to_search is True
        assert out.modalities == ("video",)
        assert out.profiles == ()
        assert out.hits == []

    async def test_video_tenant_searches_its_video_profiles(self):
        dispatcher = self._dispatcher(profiles=_video_profiles())
        captured = self._record_search(dispatcher, [_s3_hit(2)])

        out = await dispatcher._resolve_answer_search_results(
            "summarize the videos about robotics", "acme:acme", None, top_k=10
        )

        assert captured["profiles"] == _profile_names_of_type("video")
        assert out.state == GROUNDING_SEARCHED
        assert out.modalities == ("video",)
        assert out.profiles == tuple(_profile_names_of_type("video"))
        assert out.hits == [_flatten_search_hit(_s3_hit(2))]

    async def test_router_modality_decision_wins_over_query_keywords(self):
        dispatcher = self._dispatcher()
        captured = self._record_search(dispatcher, [])

        out = await dispatcher._resolve_answer_search_results(
            "summarize the videos about robotics",
            "acme:acme",
            {"detected_modalities": ["document"]},
            top_k=10,
        )

        assert captured["profiles"] == _profile_names_of_type("document")
        assert out.modalities == ("document",)
        assert out.profiles == tuple(_profile_names_of_type("document"))

    async def test_profiles_whose_inference_service_is_undeployed_are_skipped(self):
        dispatcher = self._dispatcher(service_urls={})
        captured = self._record_search(dispatcher, [])

        out = await dispatcher._resolve_answer_search_results(
            "summarize the documents and wiki pages about robotics",
            "acme:acme",
            None,
            top_k=10,
        )

        servable_without_service = [
            name
            for name in _profile_names_of_type("document", "wiki")
            if not (_SHIPPED_PROFILE_DATA[name].get("inference_services") or {}).get(
                "embedding"
            )
        ]
        assert captured["profiles"] == servable_without_service
        assert out.profiles == tuple(servable_without_service)

    async def test_a_profile_without_a_deployed_schema_is_named_not_searched(self):
        """A configured profile whose tenant schema is absent is reported.

        Searching it reads an application that does not carry its documents, so
        the answer would be grounded in an empty result that reads as no match.
        """
        document_profiles = _document_profiles()
        deployed_name = _profile_names_of_type("document")[0]
        dispatcher = self._dispatcher(
            profiles=document_profiles,
            deployed=[document_profiles[deployed_name].schema_name],
        )
        captured = self._record_search(dispatcher, [_s3_hit(1)])

        out = await dispatcher._resolve_answer_search_results(
            "summarize the documents about robotics", "acme:acme", None, top_k=10
        )

        undeployed = [
            name for name in _profile_names_of_type("document") if name != deployed_name
        ]
        assert captured["profiles"] == [deployed_name]
        assert out.state == GROUNDING_SEARCHED
        assert out.profiles == (deployed_name,)
        assert out.undeployed_profiles == tuple(undeployed)
        assert out.nothing_to_search is False
        assert out.envelope() == {
            "state": GROUNDING_SEARCHED,
            "modalities": ["document"],
            "profiles": [deployed_name],
            "degraded_profiles": [],
            "degraded_query_rewrite": None,
            "undeployed_profiles": undeployed,
            "result_count": 1,
        }

    async def test_no_deployed_schema_at_all_is_its_own_named_state(self):
        """Distinct from "no servable profile": the profiles ARE configured."""
        dispatcher = self._dispatcher(profiles=_document_profiles(), deployed=[])
        captured = self._record_search(dispatcher, [])

        out = await dispatcher._resolve_answer_search_results(
            "summarize the documents about robotics", "acme:acme", None, top_k=10
        )

        assert captured == {}
        assert out.state == GROUNDING_NO_DEPLOYED_SCHEMA_FOR_PROFILE
        assert out.nothing_to_search is True
        assert out.profiles == ()
        assert out.undeployed_profiles == tuple(_profile_names_of_type("document"))
        assert out.hits == []

    async def test_tenant_with_no_servable_profile_uses_the_configured_default(
        self, monkeypatch
    ):
        dispatcher = self._dispatcher(profiles={})
        fake_config = MagicMock()
        fake_config.get = _fake_config_get(_SHIPPED_ACTIVE_PROFILE)
        monkeypatch.setattr(
            "cogniverse_foundation.config.utils.get_config",
            lambda **kwargs: fake_config,
        )
        captured = self._record_search(dispatcher, [])

        out = await dispatcher._resolve_answer_search_results(
            "summarize the documents about robotics", "acme:acme", None, top_k=10
        )

        assert captured["profiles"] == [_SHIPPED_ACTIVE_PROFILE]
        assert out.state == GROUNDING_TENANT_DEFAULT_PROFILE
        assert out.profiles == (_SHIPPED_ACTIVE_PROFILE,)
        assert out.nothing_to_search is False

    async def test_no_servable_profile_and_no_default_has_nothing_to_search(
        self, monkeypatch
    ):
        dispatcher = self._dispatcher(profiles={})
        fake_config = MagicMock()
        fake_config.get = _fake_config_get()
        monkeypatch.setattr(
            "cogniverse_foundation.config.utils.get_config",
            lambda **kwargs: fake_config,
        )
        captured = self._record_search(dispatcher, [])

        out = await dispatcher._resolve_answer_search_results(
            "summarize the documents about robotics", "acme:acme", None, top_k=10
        )

        assert captured == {}
        assert out.state == GROUNDING_NO_SERVABLE_PROFILE
        assert out.nothing_to_search is True
        assert out.profiles == ()
        assert out.hits == []

    async def test_requested_profiles_override_the_servable_derivation(self):
        dispatcher = self._dispatcher(profiles=_document_profiles())
        captured = self._record_search(dispatcher, [])
        requested = _profile_names_of_type("video")[:1]

        out = await dispatcher._resolve_answer_search_results(
            "summarize the documents about robotics",
            "acme:acme",
            {"profiles": requested},
            top_k=10,
        )

        assert captured["profiles"] == requested
        assert out.state == GROUNDING_SEARCHED
        assert out.profiles == tuple(requested)

    async def test_requested_profile_reaches_the_search_agent_build(
        self, dispatcher, monkeypatch
    ):
        """The searched profile is the SearchAgent's own active_profile, so a
        resolved grounding profile has to reach _get_search_agent."""
        fake_config = MagicMock()
        fake_config.get = _fake_config_get(_SHIPPED_ACTIVE_PROFILE)
        monkeypatch.setattr(
            "cogniverse_foundation.config.utils.get_config",
            lambda **kwargs: fake_config,
        )
        built = []
        dispatcher._get_search_agent = lambda profile, tenant_id: (
            built.append(profile) or _SearchAgentStub(profile)
        )
        dispatcher.consult_egress_policy = lambda *a, **k: None
        dispatcher._verify_egress = lambda *a, **k: None
        dispatcher._apply_artefact_overlay = lambda *a, **k: None

        requested = _profile_names_of_type("document")
        await dispatcher._execute_search_task(
            "robots", "acme:acme", top_k=5, enrichment={"profiles": requested}
        )

        assert built == [requested[0]]


@pytest.mark.unit
@pytest.mark.asyncio
class TestAnswerEnvelopeCarriesGroundingState:
    """Every answer envelope states how it was grounded, so "this tenant serves
    nothing to search" is never returned as a confident summary of nothing."""

    @staticmethod
    def _dispatcher(profiles):
        dispatcher = AgentDispatcher(
            agent_registry=_registry_mock(),
            config_manager=_config_manager(profiles=profiles),
            schema_loader=MagicMock(),
        )
        dispatcher._init_agent_memory = lambda *a, **k: None
        dispatcher.consult_egress_policy = lambda *a, **k: None
        dispatcher._verify_egress = lambda *a, **k: None
        dispatcher._apply_artefact_overlay = lambda *a, **k: None
        return dispatcher

    async def test_summary_envelope_names_the_document_profiles_searched(
        self, monkeypatch
    ):
        dispatcher = self._dispatcher(_document_profiles())

        async def _search(query, tenant_id, top_k, **kwargs):
            return {"results": [_s3_hit(3)]}

        dispatcher._execute_search_task = _search
        _CaptureAgent.captured = {}
        monkeypatch.setattr(
            "cogniverse_agents.summarizer_agent.SummarizerAgent", _CaptureAgent
        )

        result = await dispatcher._execute_summarization_task(
            "summarize the documents about robotics", "acme:acme"
        )

        assert result["grounding"] == {
            "state": GROUNDING_SEARCHED,
            "modalities": ["document"],
            "profiles": _profile_names_of_type("document"),
            "degraded_profiles": [],
            "degraded_query_rewrite": None,
            "undeployed_profiles": [],
            "result_count": 1,
        }
        assert _CaptureAgent.captured["request"].search_results == [
            _flatten_search_hit(_s3_hit(3))
        ]

    async def test_summary_with_nothing_to_search_states_it_without_the_agent(
        self, monkeypatch
    ):
        dispatcher = self._dispatcher(_document_profiles())

        class _MustNotBuild:
            def __init__(self, *args, **kwargs):
                raise AssertionError(
                    "nothing to search — the summarizer must not be invoked"
                )

        monkeypatch.setattr(
            "cogniverse_agents.summarizer_agent.SummarizerAgent", _MustNotBuild
        )

        result = await dispatcher._execute_summarization_task(
            "summarize the videos about robotics", "acme:acme"
        )

        expected = (
            "Tenant acme:acme serves no video content, so there is nothing to "
            "search for this request."
        )
        assert result["status"] == "success"
        assert result["agent"] == "summarizer_agent"
        assert result["message"] == expected
        assert result["result"]["summary"] == expected
        assert result["result"]["key_points"] == []
        assert result["result"]["confidence_score"] == 0.0
        assert result["grounding"] == {
            "state": GROUNDING_NO_PROFILE_FOR_MODALITY,
            "modalities": ["video"],
            "profiles": [],
            "degraded_profiles": [],
            "degraded_query_rewrite": None,
            "undeployed_profiles": [],
            "result_count": 0,
        }
        assert result["result"]["metadata"]["grounding"] == result["grounding"]

    async def test_report_with_nothing_to_search_states_it_without_the_agent(
        self, monkeypatch
    ):
        dispatcher = self._dispatcher(_document_profiles())

        class _MustNotBuild:
            def __init__(self, *args, **kwargs):
                raise AssertionError(
                    "nothing to search — the report agent must not be invoked"
                )

        monkeypatch.setattr(
            "cogniverse_agents.detailed_report_agent.DetailedReportAgent", _MustNotBuild
        )

        result = await dispatcher._execute_detailed_report_task(
            "write a detailed report on the videos about robotics", "acme:acme"
        )

        expected = (
            "Tenant acme:acme serves no video content, so there is nothing to "
            "search for this request."
        )
        assert result["agent"] == "detailed_report_agent"
        assert result["message"] == expected
        assert result["result"]["executive_summary"] == expected
        assert result["result"]["detailed_findings"] == []
        assert result["grounding"] == {
            "state": GROUNDING_NO_PROFILE_FOR_MODALITY,
            "modalities": ["video"],
            "profiles": [],
            "degraded_profiles": [],
            "degraded_query_rewrite": None,
            "undeployed_profiles": [],
            "result_count": 0,
        }

    @pytest.mark.parametrize(
        "agent_name,capabilities,answer",
        [
            ("summarizer_agent", ["summarization"], "_execute_summarization_task"),
            (
                "detailed_report_agent",
                ["detailed_report", "text_generation"],
                "_execute_detailed_report_task",
            ),
        ],
    )
    async def test_streamed_nothing_to_search_ends_on_the_non_streamed_envelope(
        self, agent_name, capabilities, answer
    ):
        from cogniverse_runtime.a2a_executor import stream_agent_events

        dispatcher = self._dispatcher(_document_profiles())
        built: list = []
        dispatcher._build_answer_agent = lambda *args: built.append(args)
        entry = MagicMock()
        entry.capabilities = capabilities
        dispatcher._registry.get_agent = MagicMock(return_value=entry)
        query = "summarize the videos about robotics"
        context = {"tenant_id": "acme:acme"}

        streamed = [
            event
            async for event in stream_agent_events(
                dispatcher, agent_name, query, "acme:acme", context
            )
        ]
        dispatched = await getattr(dispatcher, answer)(query, "acme:acme", context)

        expected = (
            "Tenant acme:acme serves no video content, so there is nothing to "
            "search for this request."
        )
        assert streamed == [{"type": "final", "data": dispatched}]
        assert (dispatched["agent"], dispatched["message"]) == (agent_name, expected)
        assert built == []

    @pytest.mark.parametrize(
        "agent_name,capabilities,input_name",
        [
            ("summarizer_agent", ["summarization"], "SummarizerInput"),
            (
                "detailed_report_agent",
                ["detailed_report", "text_generation"],
                "DetailedReportInput",
            ),
        ],
    )
    async def test_streamed_nothing_to_search_with_attachments_builds_the_agent(
        self, agent_name, capabilities, input_name
    ):
        dispatcher = self._dispatcher(_document_profiles())
        built: list = []
        answer_agent = object()

        def _record_build(agent_cls, deps_cls, name, tenant_id):
            built.append((name, tenant_id))
            return answer_agent

        dispatcher._build_answer_agent = _record_build
        entry = MagicMock()
        entry.capabilities = capabilities
        dispatcher._registry.get_agent = MagicMock(return_value=entry)
        attachments = ["s3://cogniverse-ingest/acme:acme/frame.png"]

        agent, typed_input = await dispatcher.create_streaming_agent(
            agent_name,
            "summarize the videos about robotics",
            "acme:acme",
            context={"attachments": attachments},
        )

        assert agent is answer_agent
        assert (type(typed_input).__name__, typed_input.attachments) == (
            input_name,
            attachments,
        )
        assert typed_input.search_results == []
        assert built == [(agent_name, "acme:acme")]

    async def test_search_outage_fails_the_summary_instead_of_answering(
        self, monkeypatch
    ):
        """A search outage is not a tenant that has nothing to search.

        "Nothing to search" is a definite empty result and answers normally;
        an outage is an unknown, so the summary fails rather than summarizing
        the query back at the caller.
        """
        dispatcher = self._dispatcher(_document_profiles())

        async def _boom(*args, **kwargs):
            raise RuntimeError("vespa unreachable")

        dispatcher._execute_search_task = _boom
        _CaptureAgent.captured = {}
        monkeypatch.setattr(
            "cogniverse_agents.summarizer_agent.SummarizerAgent", _CaptureAgent
        )

        with pytest.raises(AnswerGroundingUnavailable) as failure:
            await dispatcher._execute_summarization_task(
                "summarize the documents about robotics", "acme:acme"
            )

        assert failure.value.profiles == tuple(_profile_names_of_type("document"))
        assert (
            failure.value.reason == "search failed: RuntimeError('vespa unreachable')"
        )
        assert _CaptureAgent.captured == {}


@pytest.mark.unit
@pytest.mark.asyncio
class TestGroundingConfigReadsLeaveTheLoop:
    """``get_config`` is lazy: its config-store reads run when a value is read.

    Each grounding read of a tenant config value has to run on a worker
    thread, or every concurrent turn stalls behind a backend GET on the loop.
    The fake records the thread each read ran on.
    """

    async def test_budget_default_profile_and_search_profile_reads_run_off_the_loop(
        self, monkeypatch
    ):
        readers: list = []

        def get(key, default=None):
            readers.append((key, threading.get_ident()))
            return _fake_config_get(_SHIPPED_ACTIVE_PROFILE)(key, default)

        fake_config = MagicMock()
        fake_config.get = get
        monkeypatch.setattr(
            "cogniverse_foundation.config.utils.get_config",
            lambda **kwargs: fake_config,
        )
        dispatcher = AgentDispatcher(
            agent_registry=_registry_mock(),
            config_manager=_config_manager(profiles={}),
            schema_loader=MagicMock(),
        )
        dispatcher._get_search_agent = lambda profile, tenant_id: _SearchAgentStub(
            profile
        )
        dispatcher.consult_egress_policy = lambda *a, **k: None
        dispatcher._verify_egress = lambda *a, **k: None
        dispatcher._apply_artefact_overlay = lambda *a, **k: None
        loop_thread = threading.get_ident()

        budget = await dispatcher._grounding_search_budget_s("acme:acme")
        plan = await dispatcher._grounding_plan("robots", "acme:acme", {}, None)
        await dispatcher._execute_search_task(
            "robots", "acme:acme", top_k=5, query_rewrite_timeout_s=1.0
        )

        assert budget == _SHIPPED_GROUNDING_BUDGET_S
        assert plan.profiles == (_SHIPPED_ACTIVE_PROFILE,)
        # resolve_default_profile reads backend.default_profiles, then
        # active_video_profile, once for the plan and once for the search.
        assert [(key, ident == loop_thread) for key, ident in readers] == [
            (GROUNDING_SEARCH_TIMEOUT_KEY, False),
            ("backend", False),
            ("active_video_profile", False),
            ("backend", False),
            ("active_video_profile", False),
        ]


class TestGroundingSearchBudgetFaultContract:
    """How the grounding budget's own config read fails.

    The budget is resolved after the profiles are planned, so a config store
    that goes down between the two reads fails the budget read alone. That is
    the same dependency outage the plan degrades on and it degrades the same
    way; a budget the config never declares is a misconfiguration and raises.
    """

    @staticmethod
    def _dispatcher():
        return AgentDispatcher(
            agent_registry=_registry_mock(),
            config_manager=_config_manager(profiles=_document_profiles()),
            schema_loader=MagicMock(),
        )

    async def test_config_outage_on_the_budget_read_fails_the_grounding(
        self, monkeypatch
    ):
        dispatcher = self._dispatcher()
        searched: list[str] = []

        async def _search(query, tenant_id, top_k, **kwargs):
            searched.append(query)
            return {"results": [_s3_hit(1)]}

        dispatcher._execute_search_task = _search

        def _down(**kwargs):
            raise ConnectionError("config store unreachable")

        monkeypatch.setattr("cogniverse_foundation.config.utils.get_config", _down)

        with pytest.raises(AnswerGroundingUnavailable) as failure:
            await dispatcher._resolve_answer_search_results(
                "summarize the documents about robotics", "acme:acme", None, top_k=10
            )

        assert searched == []
        assert failure.value.tenant_id == "acme:acme"
        assert failure.value.profiles == tuple(_profile_names_of_type("document"))
        assert failure.value.reason == (
            "search budget read failed: ConnectionError('config store unreachable')"
        )
        assert type(failure.value.__cause__) is ConnectionError

    async def test_an_undeclared_budget_raises_instead_of_searching_unbounded(
        self, monkeypatch
    ):
        dispatcher = self._dispatcher()
        searched: list[str] = []

        async def _search(query, tenant_id, top_k, **kwargs):
            searched.append(query)
            return {"results": []}

        dispatcher._execute_search_task = _search
        fake_config = MagicMock()
        fake_config.get = lambda key, default=None: default
        monkeypatch.setattr(
            "cogniverse_foundation.config.utils.get_config",
            lambda **kwargs: fake_config,
        )

        with pytest.raises(ValueError) as excinfo:
            await dispatcher._resolve_answer_search_results(
                "summarize the documents about robotics", "acme:acme", None, top_k=10
            )

        assert GROUNDING_SEARCH_TIMEOUT_KEY in str(excinfo.value)
        assert searched == []


@pytest.mark.unit
@pytest.mark.asyncio
class TestGroundingBoundsAndNamesTheQueryRewrite:
    """The rewrite is bounded by the grounding budget and named when it fails.

    A rewrite that does not answer must not consume the whole search budget,
    and the answer it degrades must say so rather than report a clean search
    of a query the caller never asked about.
    """

    @staticmethod
    def _dispatcher(deployed=None):
        dispatcher = AgentDispatcher(
            agent_registry=_registry_mock(),
            config_manager=_config_manager(
                profiles=_document_profiles(), deployed=deployed
            ),
            schema_loader=MagicMock(),
        )
        dispatcher._init_agent_memory = lambda *a, **k: None
        dispatcher.consult_egress_policy = lambda *a, **k: None
        dispatcher._verify_egress = lambda *a, **k: None
        dispatcher._apply_artefact_overlay = lambda *a, **k: None
        return dispatcher

    async def test_the_rewrite_budget_is_capped_at_the_measured_rewrite_budget(self):
        dispatcher = self._dispatcher()
        budgets: list[float] = []

        async def _search(query, tenant_id, top_k, **kwargs):
            budgets.append(kwargs["query_rewrite_timeout_s"])
            return {"results": [_s3_hit(1)]}

        dispatcher._execute_search_task = _search

        out = await dispatcher._resolve_answer_search_results(
            "summarize the documents about robotics", "acme:acme", None, top_k=10
        )

        # The shipped remainder (budget less reserve) is larger than what a
        # rewrite through the router measurably costs, so the measured budget
        # is the bound that applies.
        assert _SHIPPED_GROUNDING_BUDGET_S - GROUNDING_SEARCH_RESERVE_S == 10.0
        assert budgets == [QUERY_REWRITE_BUDGET_S]
        assert budgets == [2.8]
        assert out.state == GROUNDING_SEARCHED
        assert out.degraded_query_rewrite is None

    async def test_a_degraded_rewrite_is_named_and_the_hits_are_kept(self):
        dispatcher = self._dispatcher()

        async def _search(query, tenant_id, top_k, **kwargs):
            return {
                "results": [_s3_hit(2)],
                "query_rewrite": {"degraded": QUERY_REWRITE_TIMED_OUT},
            }

        dispatcher._execute_search_task = _search

        out = await dispatcher._resolve_answer_search_results(
            "summarize the documents about robotics", "acme:acme", None, top_k=10
        )

        assert out.hits == [_flatten_search_hit(_s3_hit(2))]
        assert out.degraded_query_rewrite == QUERY_REWRITE_TIMED_OUT
        assert out.state == GROUNDING_SEARCHED_DEGRADED
        assert out.degraded_profiles == ()
        assert out.envelope() == {
            "state": GROUNDING_SEARCHED_DEGRADED,
            "modalities": ["document"],
            "profiles": _profile_names_of_type("document"),
            "degraded_profiles": [],
            "degraded_query_rewrite": QUERY_REWRITE_TIMED_OUT,
            "undeployed_profiles": [],
            "result_count": 1,
        }

    async def test_a_failed_rewrite_reaches_the_summary_envelope(self, monkeypatch):
        dispatcher = self._dispatcher()

        async def _search(query, tenant_id, top_k, **kwargs):
            return {
                "results": [_s3_hit(3)],
                "query_rewrite": {"degraded": QUERY_REWRITE_FAILED},
            }

        dispatcher._execute_search_task = _search
        _CaptureAgent.captured = {}
        monkeypatch.setattr(
            "cogniverse_agents.summarizer_agent.SummarizerAgent", _CaptureAgent
        )

        result = await dispatcher._execute_summarization_task(
            "summarize the documents about robotics", "acme:acme"
        )

        assert result["grounding"] == {
            "state": GROUNDING_SEARCHED_DEGRADED,
            "modalities": ["document"],
            "profiles": _profile_names_of_type("document"),
            "degraded_profiles": [],
            "degraded_query_rewrite": QUERY_REWRITE_FAILED,
            "undeployed_profiles": [],
            "result_count": 1,
        }
        assert _CaptureAgent.captured["request"].search_results == [
            _flatten_search_hit(_s3_hit(3))
        ]

    async def test_a_degraded_rewrite_and_an_undeployed_profile_both_reported(self):
        """A rewrite that fails while a profile awaits its schema.

        The two are independent: one profile was not searched because the
        tenant never deployed its schema, and the query the other was searched
        with is not the rewritten one. ``degraded_query_rewrite`` takes the
        state because a search did happen; ``undeployed_profiles`` still names
        what that search left out, so neither cause is hidden by the other.
        """
        document_profiles = _document_profiles()
        deployed_name = _profile_names_of_type("document")[0]
        dispatcher = self._dispatcher(
            deployed=[document_profiles[deployed_name].schema_name]
        )
        searched_profiles: list[list[str]] = []

        async def _search(query, tenant_id, top_k, **kwargs):
            searched_profiles.append(list(kwargs["enrichment"]["profiles"]))
            return {
                "results": [_s3_hit(4)],
                "query_rewrite": {"degraded": QUERY_REWRITE_FAILED},
            }

        dispatcher._execute_search_task = _search

        out = await dispatcher._resolve_answer_search_results(
            "summarize the documents about robotics", "acme:acme", None, top_k=10
        )

        undeployed = [
            name for name in _profile_names_of_type("document") if name != deployed_name
        ]
        assert searched_profiles == [[deployed_name]]
        assert out.hits == [_flatten_search_hit(_s3_hit(4))]
        assert out.nothing_to_search is False
        assert out.envelope() == {
            "state": GROUNDING_SEARCHED_DEGRADED,
            "modalities": ["document"],
            "profiles": [deployed_name],
            "degraded_profiles": [],
            "degraded_query_rewrite": QUERY_REWRITE_FAILED,
            "undeployed_profiles": undeployed,
            "result_count": 1,
        }


@pytest.mark.unit
@pytest.mark.asyncio
class TestTenantTierResolutionRunsOffTheEventLoop:
    """Binding the tenant-routed LM must not block the serving loop.

    ``routed_lm_context_for`` resolves the tenant's router tier through a
    TTL-expiring ConfigStore read — a real Vespa round trip with retries.
    Called inline on an ``async def`` dispatch path it freezes every request,
    stream and health probe on the replica for the length of that read. The
    resolution runs in a worker thread; the resulting ``dspy.context`` is
    entered on the request task so the binding is still this task's.
    """

    BLOCK_S = 0.3

    @staticmethod
    def _router_config(monkeypatch):
        from cogniverse_foundation.config.semantic_router import SemanticRouterConfig

        cfg = MagicMock()
        cfg.get_semantic_router.return_value = SemanticRouterConfig(enabled=True)
        cfg.get = _fake_config_get(_SHIPPED_ACTIVE_PROFILE)
        cfg.get_llm_config.return_value.resolve.return_value = MagicMock(
            name="endpoint"
        )
        monkeypatch.setattr(
            "cogniverse_foundation.config.utils.get_config",
            lambda **kwargs: cfg,
        )
        return cfg

    @staticmethod
    def _blocking_routed_lm(monkeypatch, block_s, sink):
        """Replace the LM build with a blocking one that records its thread."""
        sentinel = MagicMock(name="tenant_routed_lm")

        def _create(endpoint, router, tenant_id, tier, call_site, pro_endpoint=None):
            sink.append((threading.get_ident(), call_site, tenant_id))
            time.sleep(block_s)
            return sentinel

        monkeypatch.setattr(
            "cogniverse_foundation.config.semantic_router.create_routed_lm", _create
        )
        return sentinel

    @staticmethod
    async def _ticks_during(awaitable_factory):
        ticks = 0
        stop = asyncio.Event()

        async def ticker():
            nonlocal ticks
            while not stop.is_set():
                await asyncio.sleep(0.01)
                ticks += 1

        task = asyncio.create_task(ticker())
        result = await awaitable_factory()
        stop.set()
        await task
        return ticks, result

    async def test_search_dispatch_resolves_the_tier_off_the_loop(
        self, dispatcher, monkeypatch
    ):
        import dspy

        self._router_config(monkeypatch)
        calls: list = []
        sentinel = self._blocking_routed_lm(monkeypatch, self.BLOCK_S, calls)
        bound: dict = {}

        class _LMRecordingStub(_SearchAgentStub):
            async def _process_impl(self, inp):
                bound["lm"] = dspy.settings.lm
                return await super()._process_impl(inp)

        dispatcher._get_search_agent = lambda profile, tenant_id: _LMRecordingStub(
            profile
        )
        dispatcher.consult_egress_policy = lambda *a, **k: None
        dispatcher._verify_egress = lambda *a, **k: None
        dispatcher._apply_artefact_overlay = lambda *a, **k: None

        ticks, _ = await self._ticks_during(
            lambda: dispatcher._execute_search_task("robots", "acme:acme", top_k=5)
        )

        assert [call[1] for call in calls] == ["search_agent"]
        assert calls[0][2] == "acme:acme"
        assert calls[0][0] != threading.get_ident()
        assert bound["lm"] is sentinel
        assert ticks >= 10, (
            f"only {ticks} ticks during a {self.BLOCK_S}s tier resolution — "
            "the search dispatch resolved the tenant tier on the event loop"
        )

    async def test_detailed_report_dispatch_resolves_the_tier_off_the_loop(
        self, dispatcher, monkeypatch
    ):
        import dspy

        self._router_config(monkeypatch)
        calls: list = []
        sentinel = self._blocking_routed_lm(monkeypatch, self.BLOCK_S, calls)
        bound: dict = {}

        class _LMRecordingAgent(_CaptureAgent):
            async def process(self, typed_input):
                bound["lm"] = dspy.settings.lm
                return await _CaptureAgent.process(self, typed_input)

        monkeypatch.setattr(
            "cogniverse_agents.detailed_report_agent.DetailedReportAgent",
            _LMRecordingAgent,
        )

        async def _search(query, tenant_id, top_k, **kwargs):
            return {"results": [_s3_hit(1)]}

        dispatcher._execute_search_task = _search
        dispatcher._init_agent_memory = lambda *a, **k: None
        dispatcher._apply_artefact_overlay = lambda *a, **k: None

        ticks, result = await self._ticks_during(
            lambda: dispatcher._execute_detailed_report_task(
                "report on robotics", "acme:acme"
            )
        )

        assert [call[1] for call in calls] == ["detailed_report_agent"]
        assert calls[0][0] != threading.get_ident()
        assert bound["lm"] is sentinel
        assert result["agent"] == "detailed_report_agent"
        assert ticks >= 10, (
            f"only {ticks} ticks during a {self.BLOCK_S}s tier resolution — "
            "the report dispatch resolved the tenant tier on the event loop"
        )

    async def test_concurrent_tenants_each_bind_their_own_tier_lm(
        self, dispatcher, monkeypatch
    ):
        """Two dispatches in flight together must not see each other's LM.

        The context is built in a worker thread and entered on the request
        task, so the binding is per-task; a process-global bind would hand
        whichever tenant entered last to both.
        """
        import dspy

        self._router_config(monkeypatch)
        per_tenant = {
            "acme:acme": MagicMock(name="acme_lm"),
            "peer:peer": MagicMock(name="peer_lm"),
        }
        arrived = threading.Barrier(2, timeout=10)

        def _create(endpoint, router, tenant_id, tier, call_site, pro_endpoint=None):
            arrived.wait()
            return per_tenant[tenant_id]

        monkeypatch.setattr(
            "cogniverse_foundation.config.semantic_router.create_routed_lm", _create
        )
        bound: dict = {}

        class _LMRecordingStub(_SearchAgentStub):
            async def _process_impl(self, inp):
                bound[inp.tenant_id] = dspy.settings.lm
                await asyncio.sleep(0.05)
                bound[inp.tenant_id] = dspy.settings.lm
                return await super()._process_impl(inp)

        dispatcher._get_search_agent = lambda profile, tenant_id: _LMRecordingStub(
            profile
        )
        dispatcher.consult_egress_policy = lambda *a, **k: None
        dispatcher._verify_egress = lambda *a, **k: None
        dispatcher._apply_artefact_overlay = lambda *a, **k: None
        register_deployed_schema(
            dispatcher._config_manager, "peer:peer", _SHIPPED_ACTIVE_PROFILE
        )

        await asyncio.gather(
            dispatcher._execute_search_task("robots", "acme:acme", top_k=5),
            dispatcher._execute_search_task("robots", "peer:peer", top_k=5),
        )

        assert bound == {
            "acme:acme": per_tenant["acme:acme"],
            "peer:peer": per_tenant["peer:peer"],
        }


class TestRoutedModalitySelectsItsProfile:
    """The gateway's routed source picks the profile a search runs on: a code
    question searches the tenant's default code profile, not video, and the
    answer names the search agent it was routed to."""

    def _profiles_config(self, monkeypatch, **active):
        fake_config = MagicMock()

        def get(key, default=None):
            if key.startswith("active_") and key.endswith("_profile"):
                return active.get(key.removeprefix("active_").removesuffix("_profile"))
            if key == GROUNDING_SEARCH_TIMEOUT_KEY:
                return _SHIPPED_GROUNDING_BUDGET_S
            return default

        fake_config.get = get
        monkeypatch.setattr(
            "cogniverse_foundation.config.utils.get_config",
            lambda **kwargs: fake_config,
        )

    def _capturing(self, dispatcher):
        captured = {"built": []}

        class _Stub(_SearchAgentStub):
            async def _process_impl(self, inp):
                captured["modality"] = inp.modality
                return await super()._process_impl(inp)

        def _build(profile, tenant_id):
            captured["built"].append(profile)
            return _Stub(profile)

        dispatcher._get_search_agent = _build
        dispatcher.consult_egress_policy = lambda *a, **k: None
        dispatcher._verify_egress = lambda *a, **k: None
        dispatcher._apply_artefact_overlay = lambda *a, **k: None
        return captured

    @pytest.mark.parametrize(
        "modality, profile, searched_as",
        [
            ("document", "document_text_semantic", "document"),
            ("code", "code_lateon_mv", "code"),
            ("wiki", "wiki_semantic", "wiki"),
            ("video", "video_custom_mv_frame", "video"),
        ],
        ids=["document", "code", "wiki", "video"],
    )
    async def test_the_routed_modality_searches_its_default_profile(
        self, dispatcher, monkeypatch, modality, profile, searched_as
    ):
        self._profiles_config(
            monkeypatch,
            video="video_custom_mv_frame",
            document="document_text_semantic",
            code="code_lateon_mv",
            wiki="wiki_semantic",
        )
        captured = self._capturing(dispatcher)

        await dispatcher._execute_search_task(
            "quarterly earnings", "acme:acme", top_k=5, modality=modality
        )

        assert (captured["built"], captured["modality"]) == ([profile], searched_as)

    async def test_a_code_route_for_a_tenant_without_code_answers_why(
        self, dispatcher, monkeypatch
    ):
        self._profiles_config(monkeypatch, video="video_custom_mv_frame")
        captured = self._capturing(dispatcher)
        dispatcher._registry.get_agent.return_value = MagicMock(
            capabilities=["search", "retrieval"]
        )

        answer = await dispatcher._execute_downstream_agent(
            agent_name="code_search_agent",
            query="quarterly earnings",
            tenant_id="acme:acme",
            top_k=5,
            modality="code",
        )

        assert captured["built"] == []
        assert answer == {
            "status": "success",
            "agent": "code_search_agent",
            "message": "No code content indexed for tenant 'acme:acme'",
            "results_count": 0,
            "results": [],
        }

    async def test_the_gateway_modality_reaches_the_search(
        self, dispatcher, monkeypatch
    ):
        self._profiles_config(
            monkeypatch,
            video="video_custom_mv_frame",
            document="document_text_semantic",
            wiki="wiki_semantic",
        )
        captured = self._capturing(dispatcher)
        dispatcher._registry.get_agent.return_value = MagicMock(capabilities=["search"])

        answer = await dispatcher._execute_downstream_agent(
            agent_name="wiki_search_agent",
            query="quarterly earnings",
            tenant_id="acme:acme",
            top_k=5,
            modality="wiki",
        )

        assert (captured["built"], captured["modality"], answer["agent"]) == (
            ["wiki_semantic"],
            "wiki",
            "wiki_search_agent",
        )
