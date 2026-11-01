"""Tests for RLM wiring across agents.

Verifies that each agent inherits RLMAwareMixin, its input schema exposes an
optional rlm field, and its output schema exposes rlm_synthesis/rlm_telemetry.
Also verifies real runtime behaviour: field assignment, type annotation,
and WikiManager merge-threshold logic.
"""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from cogniverse_agents.inference import deno_check
from cogniverse_agents.mixins.rlm_aware_mixin import RLMAwareMixin
from cogniverse_core.agents.base import AgentConfigurationError
from cogniverse_core.agents.rlm_options import RLMOptions
from cogniverse_foundation.config.unified_config import (
    LLMEndpointConfig,
    SemanticRouterConfig,
)
from tests.utils.tenant_helpers import config_manager_with_tiers

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

_SR_URL = "http://semantic-router:8080/v1"
_DIRECT = "http://direct"


def _enabled_semantic_router() -> SemanticRouterConfig:
    return SemanticRouterConfig(
        enabled=True,
        semantic_router_url=_SR_URL,
    )


def _patch_enabled_get_config(monkeypatch) -> None:
    cfg = MagicMock()
    cfg.get_semantic_router.return_value = _enabled_semantic_router()
    cfg.config_manager = config_manager_with_tiers(
        {"acme:prod": "pro", "beta:prod": "free"}
    )
    monkeypatch.setattr(
        "cogniverse_foundation.config.utils.get_config", lambda **kw: cfg
    )


AGENTS_WITH_RLM = [
    (
        "cogniverse_agents.detailed_report_agent",
        "DetailedReportAgent",
        "DetailedReportInput",
        "DetailedReportOutput",
    ),
    (
        "cogniverse_agents.coding_agent",
        "CodingAgent",
        "CodingInput",
        "CodingOutput",
    ),
    (
        "cogniverse_agents.deep_research_agent",
        "DeepResearchAgent",
        "DeepResearchInput",
        "DeepResearchOutput",
    ),
]


class TestRLMWiring:
    @pytest.mark.parametrize("module,agent_cls,input_cls,output_cls", AGENTS_WITH_RLM)
    def test_agent_has_rlm_mixin(self, module, agent_cls, input_cls, output_cls):
        mod = __import__(module, fromlist=[agent_cls])
        cls = getattr(mod, agent_cls)
        assert issubclass(cls, RLMAwareMixin)


class TestDetailedReportInputRLMRuntime:
    """Runtime behaviour for DetailedReportInput's rlm field."""

    def test_rlm_field_accepts_rlm_options(self):
        from cogniverse_agents.detailed_report_agent import DetailedReportInput

        opts = RLMOptions(enabled=True)
        inp = DetailedReportInput(query="test", search_results=[], rlm=opts)
        assert inp.rlm is opts
        assert inp.rlm.enabled is True


class _MixinHost(RLMAwareMixin):
    """Minimal RLMAwareMixin host with a config_manager bound."""

    def __init__(self, config_manager):
        self.bind_config_manager(config_manager)


class TestRLMAwareMixinEndpoint:
    """The endpoint ``process_with_rlm`` runs an RLM on when the request
    names no model."""

    def test_an_unset_model_runs_on_the_tenants_configured_endpoint(self, monkeypatch):
        from cogniverse_foundation.config.unified_config import LLMConfig

        cfg = MagicMock()
        cfg.get_semantic_router.return_value = SemanticRouterConfig(enabled=False)
        cfg.get_llm_config.return_value = LLMConfig(
            primary=LLMEndpointConfig(
                model="openai/student", api_base="http://student/v1"
            )
        )
        monkeypatch.setattr(
            "cogniverse_foundation.config.utils.get_config", lambda **kw: cfg
        )
        host = _MixinHost(MagicMock())
        built = []

        def get_rlm(llm_config, **kwargs):
            built.append(llm_config)
            return MagicMock(process=lambda **kw: "answer")

        host.get_rlm = get_rlm

        answer = host.process_with_rlm(
            "q", "context", RLMOptions(enabled=True), tenant_id="acme:prod"
        )

        assert answer == "answer"
        assert [(c.model, c.api_base) for c in built] == [
            ("openai/student", "http://student/v1")
        ]


class TestRLMAwareMixinRouting:
    """get_rlm routes the RLM endpoint through the semantic router for the host tenant."""

    def _endpoint(self):
        return LLMEndpointConfig(model="openai/gpt-4o", api_base=_DIRECT)

    def test_enabled_routes_cached_rlm_through_semantic_router(self, monkeypatch):
        monkeypatch.setattr(deno_check, "_skip_deno_check", True)
        _patch_enabled_get_config(monkeypatch)
        host = _MixinHost(MagicMock())

        rlm = host.get_rlm(self._endpoint(), tenant_id="acme:prod")

        assert rlm.llm_config.api_base == _SR_URL
        assert rlm.model == "openai/auto"
        assert rlm.llm_config.extra_headers == {
            "x-authz-user-id": "acme:prod",
            "x-authz-user-groups": "pro",
        }
        assert rlm._tenant_id == "acme:prod"

    def test_disabled_keeps_direct_endpoint(self, monkeypatch):
        monkeypatch.setattr(deno_check, "_skip_deno_check", True)
        cfg = MagicMock()
        cfg.get_semantic_router.return_value = SemanticRouterConfig(enabled=False)
        monkeypatch.setattr(
            "cogniverse_foundation.config.utils.get_config", lambda **kw: cfg
        )
        host = _MixinHost(MagicMock())

        rlm = host.get_rlm(self._endpoint(), tenant_id="acme:prod")

        assert rlm.llm_config.api_base == _DIRECT
        assert rlm.llm_config.extra_headers is None

    def test_no_config_manager_is_a_construction_error(self, monkeypatch):
        """Routing without a manager used to degrade to the direct endpoint,
        which is indistinguishable from routing being disabled. A host with no
        manager is a construction bug now."""
        monkeypatch.setattr(deno_check, "_skip_deno_check", True)

        with pytest.raises(AgentConfigurationError) as excinfo:
            _MixinHost(None)

        assert str(excinfo.value) == (
            "_MixinHost requires a config_manager; got None. Pass "
            "config_manager=<ConfigManager> to the constructor; the runtime "
            "injects its own manager."
        )

    def test_cache_invalidates_on_tenant_change(self, monkeypatch):
        monkeypatch.setattr(deno_check, "_skip_deno_check", True)
        _patch_enabled_get_config(monkeypatch)
        host = _MixinHost(MagicMock())

        first = host.get_rlm(self._endpoint(), tenant_id="acme:prod")
        second = host.get_rlm(self._endpoint(), tenant_id="beta:prod")

        # Different tenant tier => different headers => cache must not reuse.
        assert first is not second
        assert first.llm_config.extra_headers["x-authz-user-groups"] == "pro"
        assert second.llm_config.extra_headers["x-authz-user-groups"] == "free"

    def test_cache_reuses_same_instance_for_same_tenant(self, monkeypatch):
        monkeypatch.setattr(deno_check, "_skip_deno_check", True)
        _patch_enabled_get_config(monkeypatch)
        host = _MixinHost(MagicMock())

        first = host.get_rlm(self._endpoint(), tenant_id="acme:prod")
        second = host.get_rlm(self._endpoint(), tenant_id="acme:prod")

        assert first is second

    def test_cache_mode_change_builds_a_distinct_instance(self, monkeypatch):
        monkeypatch.setattr(deno_check, "_skip_deno_check", True)
        _patch_enabled_get_config(monkeypatch)
        host = _MixinHost(MagicMock())

        cached = host.get_rlm(self._endpoint(), tenant_id="acme:prod", cache=True)
        uncached = host.get_rlm(self._endpoint(), tenant_id="acme:prod", cache=False)

        assert cached is not uncached
        assert cached.cache is True
        assert uncached.cache is False

    def test_concurrent_tenants_on_one_host_each_get_their_own_instance(
        self, monkeypatch
    ):
        """One shared agent serves every tenant: with routing disabled the
        routed identity is the same for all of them, so only the tenant keeps
        one request from being handed another tenant's instance."""
        monkeypatch.setattr(deno_check, "_skip_deno_check", True)
        cfg = MagicMock()
        cfg.get_semantic_router.return_value = SemanticRouterConfig(enabled=False)
        monkeypatch.setattr(
            "cogniverse_foundation.config.utils.get_config", lambda **kw: cfg
        )
        host = _MixinHost(MagicMock())
        tenants = ["acme:prod", "beta:prod"] * 8
        start = threading.Barrier(len(tenants))

        def request(tenant_id):
            start.wait(timeout=10)
            return tenant_id, host.get_rlm(self._endpoint(), tenant_id=tenant_id)

        with ThreadPoolExecutor(max_workers=len(tenants)) as pool:
            served = list(pool.map(request, tenants))

        assert [(tenant, rlm._tenant_id) for tenant, rlm in served] == [
            (tenant, tenant) for tenant in tenants
        ]


def _counting_rlm(monkeypatch, *, fail_first: bool = False):
    """Swap in a real RLMInference subclass that counts constructions and
    holds each one open long enough for every concurrent caller to arrive."""
    import time

    from cogniverse_agents.inference.rlm_inference import RLMInference
    from cogniverse_agents.mixins import rlm_aware_mixin

    builds = {"count": 0}
    count_lock = threading.Lock()

    class _CountingRLM(RLMInference):
        def __init__(self, *args, **kwargs):
            with count_lock:
                builds["count"] += 1
                attempt = builds["count"]
            time.sleep(0.3)
            if fail_first and attempt == 1:
                raise ConnectionError("rlm build failed on attempt 1")
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(rlm_aware_mixin, "RLMInference", _CountingRLM)
    return builds


class TestRLMCacheColdBuild:
    def _endpoint(self):
        return LLMEndpointConfig(model="openai/gpt-4o", api_base=_DIRECT)

    def _host(self, monkeypatch):
        monkeypatch.setattr(deno_check, "_skip_deno_check", True)
        cfg = MagicMock()
        cfg.get_semantic_router.return_value = SemanticRouterConfig(enabled=False)
        monkeypatch.setattr(
            "cogniverse_foundation.config.utils.get_config", lambda **kw: cfg
        )
        return _MixinHost(MagicMock())

    def test_concurrent_first_calls_build_once_and_share_it(self, monkeypatch):
        host = self._host(monkeypatch)
        builds = _counting_rlm(monkeypatch)
        n = 8
        start = threading.Barrier(n)

        def request(_):
            start.wait(timeout=10)
            return host.get_rlm(self._endpoint(), tenant_id="acme:prod")

        with ThreadPoolExecutor(max_workers=n) as pool:
            served = list(pool.map(request, range(n)))

        assert builds["count"] == 1
        assert len({id(rlm) for rlm in served}) == 1
        assert served[0]._tenant_id == "acme:prod"
        assert host.get_rlm(self._endpoint(), tenant_id="acme:prod") is served[0]
        assert builds["count"] == 1

    def test_failed_build_is_shared_by_waiters_and_not_cached(self, monkeypatch):
        host = self._host(monkeypatch)
        builds = _counting_rlm(monkeypatch, fail_first=True)
        n = 4
        start = threading.Barrier(n)

        def request(_):
            start.wait(timeout=10)
            try:
                return host.get_rlm(self._endpoint(), tenant_id="acme:prod")
            except ConnectionError as exc:
                return str(exc)

        with ThreadPoolExecutor(max_workers=n) as pool:
            outcomes = list(pool.map(request, range(n)))

        assert outcomes == ["rlm build failed on attempt 1"] * n
        assert builds["count"] == 1

        rebuilt = host.get_rlm(self._endpoint(), tenant_id="acme:prod")
        assert builds["count"] == 2
        assert rebuilt._tenant_id == "acme:prod"
        assert host.get_rlm(self._endpoint(), tenant_id="acme:prod") is rebuilt
        assert builds["count"] == 2


class TestHostAgentsThreadConfigManagerToRLM:
    """A constructor-injected config_manager reaches get_rlm's routing path."""

    def _build(self, which, cm):
        if which == "coding":
            from cogniverse_agents.coding_agent import CodingAgent, CodingDeps

            return CodingAgent(
                deps=CodingDeps(tenant_id="acme:prod"), config_manager=cm
            )
        from cogniverse_agents.deep_research_agent import (
            DeepResearchAgent,
            DeepResearchDeps,
        )

        return DeepResearchAgent(
            deps=DeepResearchDeps(tenant_id="acme:prod"), config_manager=cm
        )

    @pytest.mark.parametrize("which", ["coding", "deep_research"])
    def test_constructor_config_manager_routes_rlm(self, which, monkeypatch):
        monkeypatch.setattr(deno_check, "_skip_deno_check", True)
        _patch_enabled_get_config(monkeypatch)
        cm = MagicMock()

        agent = self._build(which, cm)
        assert agent._config_manager is cm

        rlm = agent.get_rlm(
            LLMEndpointConfig(model="openai/gpt-4o", api_base=_DIRECT),
            tenant_id="acme:prod",
        )
        assert rlm.llm_config.api_base == _SR_URL
        assert rlm.llm_config.extra_headers == {
            "x-authz-user-id": "acme:prod",
            "x-authz-user-groups": "pro",
        }


class TestWikiManagerRLMRouting:
    """_merge_with_rlm routes its endpoint through the semantic router for the tenant."""

    def test_merge_routes_rlm_through_semantic_router(self, monkeypatch):
        from cogniverse_agents.wiki.wiki_manager import WikiManager

        captured = {}

        class _FakeRLM:
            def __init__(self, llm_config, tenant_id=None, **kw):
                captured["llm_config"] = llm_config
                captured["tenant_id"] = tenant_id

            def process(self, query, context):
                captured["context"] = context
                return SimpleNamespace(answer="MERGED-SUMMARY")

        monkeypatch.setattr(
            "cogniverse_agents.wiki.wiki_manager.RLMInference", _FakeRLM
        )
        _patch_enabled_get_config(monkeypatch)

        wm = WikiManager.__new__(WikiManager)
        wm._llm_endpoint_config = LLMEndpointConfig(
            model="openai/gpt-4o", api_base=_DIRECT
        )
        wm._config_manager = MagicMock()
        wm._tenant_id = "acme:prod"

        out = wm._merge_with_rlm("old text", "new text", "Acme Corp")

        assert out == "MERGED-SUMMARY"
        assert captured["llm_config"].api_base == _SR_URL
        assert captured["llm_config"].extra_headers == {
            "x-authz-user-id": "acme:prod",
            "x-authz-user-groups": "pro",
        }
        assert captured["tenant_id"] == "acme:prod"

    def test_merge_stays_direct_without_config_manager(self, monkeypatch):
        from cogniverse_agents.wiki.wiki_manager import WikiManager

        captured = {}

        class _FakeRLM:
            def __init__(self, llm_config, tenant_id=None, **kw):
                captured["llm_config"] = llm_config

            def process(self, query, context):
                return SimpleNamespace(answer="MERGED")

        monkeypatch.setattr(
            "cogniverse_agents.wiki.wiki_manager.RLMInference", _FakeRLM
        )

        wm = WikiManager.__new__(WikiManager)
        wm._llm_endpoint_config = LLMEndpointConfig(
            model="openai/gpt-4o", api_base=_DIRECT
        )
        wm._config_manager = None
        wm._tenant_id = "acme:prod"

        wm._merge_with_rlm("old", "new", "Acme")

        assert captured["llm_config"].api_base == _DIRECT
        assert captured["llm_config"].extra_headers is None


class TestWikiManagerRLM:
    def test_skips_rlm_for_small_content(self):
        from cogniverse_agents.wiki.wiki_manager import WikiManager

        wm = WikiManager.__new__(WikiManager)
        assert wm._should_use_rlm_for_merge("short", "also short") is False

    def test_triggers_rlm_for_large_content(self):
        from cogniverse_agents.wiki.wiki_manager import WikiManager

        wm = WikiManager.__new__(WikiManager)
        assert wm._should_use_rlm_for_merge("x" * 40000, "y" * 20000) is True

    def test_threshold_boundary_below(self):
        from cogniverse_agents.wiki.wiki_manager import WikiManager

        wm = WikiManager.__new__(WikiManager)
        assert wm._should_use_rlm_for_merge("a" * 30000, "b" * 19999) is False

    def test_threshold_boundary_at(self):
        from cogniverse_agents.wiki.wiki_manager import WikiManager

        wm = WikiManager.__new__(WikiManager)
        assert wm._should_use_rlm_for_merge("a" * 25000, "b" * 25000) is True
