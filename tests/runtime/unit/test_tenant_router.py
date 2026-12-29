"""Unit tests for the tenant extensibility router.

All external dependencies (ConfigManager, Mem0MemoryManager) are mocked
so the tests run without live Vespa or LM instances.
"""

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cogniverse_runtime.routers import tenant
from cogniverse_sdk.interfaces.config_store import ConfigScope


@pytest.fixture(autouse=True)
def reset_config_manager():
    """Ensure module-level config manager is cleared between tests."""
    original = tenant._config_manager
    yield
    tenant._config_manager = original


from cogniverse_runtime.config_loader import WorkflowSettings, get_workflow_settings
from tests.utils.argo_api import recorded_optimizer_run


def _configure_workflow(
    api_url=None,
    namespace="cogniverse",
    service_account="default",
    job_template="cogniverse-job-runner",
    optimization_template="cogniverse-optimization-runner",
):
    """Set the cached workflow settings the tenant router reads."""
    get_workflow_settings._instance = WorkflowSettings(
        api_url=api_url,
        namespace=namespace,
        service_account=service_account,
        job_template=job_template,
        optimization_template=optimization_template,
    )


@pytest.fixture(autouse=True)
def reset_workflow_settings():
    """Reset workflow settings between tests; default has templates set."""
    _configure_workflow()
    yield
    if hasattr(get_workflow_settings, "_instance"):
        del get_workflow_settings._instance


@pytest.fixture
def mock_config_manager():
    """Mock ConfigManager with a backing store."""
    cm = MagicMock()
    store = MagicMock()
    cm.store = store
    return cm


@pytest.fixture
def tenant_client(mock_config_manager):
    """TestClient with the tenant router mounted and a mock config manager."""
    tenant.set_config_manager(mock_config_manager)
    app = FastAPI()
    app.include_router(tenant.router)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, mock_config_manager


@pytest.mark.unit
@pytest.mark.ci_fast
class TestSetInstructions:
    def test_stores_text_in_config_manager(self, tenant_client):
        client, cm = tenant_client
        resp = client.put(
            "/acme/instructions",
            json={"text": "Always respond in bullet points."},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["text"] == "Always respond in bullet points."
        assert data["updated_at"]

        cm.set_config_value.assert_called_once()
        call_kwargs = cm.set_config_value.call_args.kwargs
        assert call_kwargs["tenant_id"] == "acme"
        assert call_kwargs["service"] == "tenant_instructions"
        assert call_kwargs["config_key"] == "system_prompt"
        assert call_kwargs["config_value"]["text"] == "Always respond in bullet points."
        assert call_kwargs["scope"] == ConfigScope.SYSTEM

    def test_returns_text_and_updated_at(self, tenant_client):
        client, _ = tenant_client
        resp = client.put("/acme/instructions", json={"text": "Be concise."})
        assert resp.status_code == 200
        data = resp.json()
        assert "updated_at" in data
        datetime.fromisoformat(data["updated_at"])


@pytest.mark.unit
@pytest.mark.ci_fast
class TestGetInstructions:
    def test_returns_stored_instructions(self, tenant_client):
        client, cm = tenant_client
        cm.get_config_value.return_value = {
            "text": "Focus on video search.",
            "updated_at": "2024-01-01T00:00:00+00:00",
        }

        resp = client.get("/acme/instructions")
        assert resp.status_code == 200
        data = resp.json()
        assert data["text"] == "Focus on video search."
        assert data["updated_at"] == "2024-01-01T00:00:00+00:00"

    def test_404_when_not_set(self, tenant_client):
        client, cm = tenant_client
        cm.get_config_value.return_value = None

        resp = client.get("/acme/instructions")
        assert resp.status_code == 404

    def test_404_when_empty_value(self, tenant_client):
        client, cm = tenant_client
        cm.get_config_value.return_value = {}

        resp = client.get("/acme/instructions")
        assert resp.status_code == 404

    def test_get_reads_through_the_manager(self, tenant_client):
        """The read must go through ConfigManager.get_config_value — it
        canonicalizes the tenant exactly like set_instructions' write; a raw
        store read looks up a key the write never produced and always 404s."""
        client, cm = tenant_client
        cm.get_config_value.return_value = None

        client.get("/myorg/instructions")

        cm.get_config_value.assert_called_once()
        call_kwargs = cm.get_config_value.call_args.kwargs
        assert call_kwargs["tenant_id"] == "myorg"
        assert call_kwargs["service"] == "tenant_instructions"
        assert call_kwargs["config_key"] == "system_prompt"
        cm.store.get_config.assert_not_called()


@pytest.mark.unit
@pytest.mark.ci_fast
class TestDeleteInstructions:
    def test_clears_instructions(self, tenant_client):
        client, cm = tenant_client
        resp = client.delete("/acme/instructions")
        assert resp.status_code == 200
        assert resp.json()["status"] == "cleared"

    def test_writes_empty_text_on_delete(self, tenant_client):
        client, cm = tenant_client
        client.delete("/acme/instructions")

        cm.set_config_value.assert_called_once()
        call_kwargs = cm.set_config_value.call_args.kwargs
        assert call_kwargs["config_value"]["text"] == ""
        assert call_kwargs["scope"] == ConfigScope.SYSTEM


@pytest.mark.unit
@pytest.mark.ci_fast
class TestCreateMemory:
    def test_creates_user_memory(self, tenant_client):
        client, _ = tenant_client
        mgr = MagicMock()
        mgr.memory = MagicMock()
        mgr.add_memory.return_value = "mem-123"

        with patch(
            "cogniverse_runtime.routers.tenant.Mem0MemoryManager", return_value=mgr
        ):
            resp = client.post("/acme/memories", json={"text": "I prefer dark mode"})

        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "saved"
        assert data["id"] == "mem-123"
        assert data["type"] == "preference"
        # User-posted memories pass infer=False so the LLM extraction step
        # is skipped (the user wrote exactly what they want stored).
        mgr.add_memory.assert_called_once_with(
            content="I prefer dark mode",
            tenant_id="acme:acme",
            agent_name="_user_memories",
            metadata={},
            infer=False,
        )

    def test_creates_memory_with_category(self, tenant_client):
        client, _ = tenant_client
        mgr = MagicMock()
        mgr.memory = MagicMock()
        mgr.add_memory.return_value = "mem-456"

        with patch(
            "cogniverse_runtime.routers.tenant.Mem0MemoryManager", return_value=mgr
        ):
            resp = client.post(
                "/acme/memories",
                json={"text": "Always use ColPali", "category": "search"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["category"] == "search"
        mgr.add_memory.assert_called_once_with(
            content="Always use ColPali",
            tenant_id="acme:acme",
            agent_name="_user_memories",
            metadata={"category": "search"},
            infer=False,
        )

    def test_simple_form_tenant_is_canonicalized_to_org_tenant(self, tenant_client):
        """A bare-form tenant id must reach the mem0 seam as org:tenant.

        mem0 partitions rows by the exact user_id string, so a raw "acme"
        write would land in a partition the canonical-form readers never
        query."""
        client, _ = tenant_client
        mgr = MagicMock()
        mgr.memory = MagicMock()
        mgr.add_memory.return_value = "mem-789"

        with patch(
            "cogniverse_runtime.routers.tenant.Mem0MemoryManager", return_value=mgr
        ) as mm_cls:
            resp = client.post("/acme/memories", json={"text": "note"})

        assert resp.status_code == 200
        mm_cls.assert_called_once_with("acme:acme")
        assert mgr.add_memory.call_args.kwargs["tenant_id"] == "acme:acme"


@pytest.mark.unit
@pytest.mark.ci_fast
class TestListMemories:
    def _mock_mgr(self, memories: List[Dict[str, Any]]):
        """Return a mock Mem0MemoryManager with pre-configured memories."""
        mgr = MagicMock()
        mgr.memory = MagicMock()
        mgr.get_all_memories.return_value = memories
        mgr.search_memory.return_value = memories
        return mgr

    def test_list_all_returns_memories_with_type(self, tenant_client):
        client, _ = tenant_client
        raw = [
            {
                "id": "m1",
                "memory": "User prefers dark mode",
                "metadata": {},
                "created_at": "2024-01-01",
            },
            {
                "id": "m2",
                "memory": "User is in UTC+5",
                "metadata": {},
                "created_at": "2024-01-02",
            },
        ]
        mgr = self._mock_mgr(raw)

        with patch(
            "cogniverse_runtime.routers.tenant.Mem0MemoryManager", return_value=mgr
        ):
            resp = client.get("/acme/memories")

        assert resp.status_code == 200
        data = resp.json()
        assert data["count"] >= 2
        mem = data["memories"][0]
        assert mem["id"] == "m1"
        assert mem["type"] in ("preference", "strategy")
        assert "owned" in mem

    def test_search_query_calls_search_memory(self, tenant_client):
        client, cm = tenant_client
        cm.list_agent_names.return_value = ["search_agent", "summarizer_agent"]
        raw = [{"id": "m1", "memory": "strategy A", "metadata": {}}]
        mgr = self._mock_mgr(raw)

        with patch(
            "cogniverse_runtime.routers.tenant.Mem0MemoryManager", return_value=mgr
        ):
            resp = client.get("/acme/memories?q=strategy&limit=10")

        assert resp.status_code == 200
        assert [c.kwargs["agent_name"] for c in mgr.search_memory.call_args_list] == [
            "_user_memories",
            "_strategy_store_search_agent",
            "_strategy_store_summarizer_agent",
        ]
        cm.list_agent_names.assert_called_once_with("acme:acme")

    def test_no_query_calls_get_all(self, tenant_client):
        client, cm = tenant_client
        cm.list_agent_names.return_value = ["search_agent"]
        mgr = self._mock_mgr([])

        with patch(
            "cogniverse_runtime.routers.tenant.Mem0MemoryManager", return_value=mgr
        ):
            resp = client.get("/acme/memories")

        assert resp.status_code == 200
        assert [
            c.kwargs["agent_name"] for c in mgr.get_all_memories.call_args_list
        ] == ["_user_memories", "_strategy_store_search_agent"]

    def test_agent_name_scopes_list_to_that_agent(self, tenant_client):
        """agent_name filters to one agent's mem0 store (agent_id=agent_name),
        instead of iterating the default namespaces — so the returned count is
        actually agent-scoped, matching the gateway's '(agent=X)' reply."""
        client, _ = tenant_client
        mgr = self._mock_mgr([{"id": "m1", "memory": "learned", "metadata": {}}])

        with patch(
            "cogniverse_runtime.routers.tenant.Mem0MemoryManager", return_value=mgr
        ):
            resp = client.get("/acme/memories?agent_name=document_agent")

        assert resp.status_code == 200
        assert mgr.get_all_memories.call_count == 1
        assert mgr.get_all_memories.call_args.kwargs["agent_name"] == "document_agent"

    def test_agent_name_with_query_scopes_search(self, tenant_client):
        client, _ = tenant_client
        mgr = self._mock_mgr([{"id": "m1", "memory": "x", "metadata": {}}])

        with patch(
            "cogniverse_runtime.routers.tenant.Mem0MemoryManager", return_value=mgr
        ):
            resp = client.get("/acme/memories?agent_name=search_agent&q=cats")

        assert resp.status_code == 200
        assert mgr.search_memory.call_count == 1
        assert mgr.search_memory.call_args.kwargs["agent_name"] == "search_agent"

    def test_type_filter_restricts_namespace(self, tenant_client):
        client, cm = tenant_client
        cm.list_agent_names.return_value = ["search_agent"]
        raw = [{"id": "s1", "memory": "Use chunk retrieval", "metadata": {}}]
        mgr = self._mock_mgr(raw)

        with patch(
            "cogniverse_runtime.routers.tenant.Mem0MemoryManager", return_value=mgr
        ):
            resp = client.get("/acme/memories?type=strategy")

        assert resp.status_code == 200
        data = resp.json()
        assert data["count"] == 1
        assert data["memories"][0]["type"] == "strategy"
        assert data["memories"][0]["owned"] is False
        assert [
            c.kwargs["agent_name"] for c in mgr.get_all_memories.call_args_list
        ] == ["_strategy_store_search_agent"]

    def test_unknown_type_returns_400(self, tenant_client):
        client, _ = tenant_client
        mgr = self._mock_mgr([])

        with patch(
            "cogniverse_runtime.routers.tenant.Mem0MemoryManager", return_value=mgr
        ):
            resp = client.get("/acme/memories?type=bogus")

        assert resp.status_code == 400

    def test_preference_type_is_owned(self, tenant_client):
        client, _ = tenant_client
        raw = [{"id": "p1", "memory": "dark mode", "metadata": {"category": "ui"}}]
        mgr = self._mock_mgr(raw)

        with patch(
            "cogniverse_runtime.routers.tenant.Mem0MemoryManager", return_value=mgr
        ):
            resp = client.get("/acme/memories?type=preference")

        data = resp.json()
        assert data["memories"][0]["owned"] is True
        assert data["memories"][0]["type"] == "preference"
        assert data["memories"][0]["category"] == "ui"

    def test_503_when_memory_not_initialised(self, tenant_client):
        client, _ = tenant_client
        mgr = MagicMock()
        mgr.memory = None  # not initialised

        with (
            patch(
                "cogniverse_runtime.routers.tenant.Mem0MemoryManager", return_value=mgr
            ),
            patch(
                "cogniverse_runtime.memory_init.lazy_init_memory",
                side_effect=RuntimeError("denseon missing"),
            ),
        ):
            resp = client.get("/acme/memories")

        assert resp.status_code == 503
        assert resp.json() == {
            "detail": {
                "error": "memory_unavailable",
                "message": "Memory backend not initialised for tenant acme:acme.",
                "failure": "RuntimeError",
                "tenant_id": "acme:acme",
            }
        }
        assert "denseon" not in resp.text


@pytest.mark.unit
@pytest.mark.ci_fast
class TestDeleteMemory:
    def test_deletes_user_owned_by_id(self, tenant_client):
        client, _ = tenant_client
        mgr = MagicMock()
        mgr.memory = MagicMock()
        mgr.memory.get.return_value = {
            "id": "mem-abc123",
            "memory": "dark mode",
            "user_id": "acme:acme",
            "agent_id": "_user_memories",
        }
        mgr.delete_memory.return_value = True

        with patch(
            "cogniverse_runtime.routers.tenant.Mem0MemoryManager", return_value=mgr
        ):
            resp = client.delete("/acme/memories/mem-abc123")

        assert resp.status_code == 200
        assert resp.json()["status"] == "deleted"
        mgr.delete_memory.assert_called_once_with(
            memory_id="mem-abc123",
            tenant_id="acme:acme",
            agent_name="_user_memories",
        )

    def test_404_when_the_memory_does_not_exist(self, tenant_client):
        client, _ = tenant_client
        mgr = MagicMock()
        mgr.memory = MagicMock()
        mgr.memory.get.return_value = None

        with patch(
            "cogniverse_runtime.routers.tenant.Mem0MemoryManager", return_value=mgr
        ):
            resp = client.delete("/acme/memories/no-such-id")

        assert resp.status_code == 404
        assert resp.json() == {
            "detail": "Memory no-such-id not found among the memories of _user_memories"
        }
        mgr.delete_memory.assert_not_called()


@pytest.mark.unit
@pytest.mark.ci_fast
class TestClearMemories:
    def test_clears_user_memories_only(self, tenant_client):
        """Bulk clear without category clears all user memories, not system."""
        client, _ = tenant_client
        mgr = MagicMock()
        mgr.memory = MagicMock()
        mgr.clear_agent_memory.return_value = True

        with patch(
            "cogniverse_runtime.routers.tenant.Mem0MemoryManager", return_value=mgr
        ):
            resp = client.delete("/acme/memories")

        assert resp.status_code == 200
        assert resp.json()["status"] == "cleared"
        mgr.clear_agent_memory.assert_called_once_with(
            tenant_id="acme:acme",
            agent_name="_user_memories",
        )

    def test_clears_by_category(self, tenant_client):
        """Clear with category filter deletes matching user memories."""
        client, _ = tenant_client
        mgr = MagicMock()
        mgr.memory = MagicMock()
        mgr.get_all_memories.return_value = [
            {"id": "m1", "memory": "dark mode", "metadata": {"category": "ui"}},
            {"id": "m2", "memory": "UTC+5", "metadata": {"category": "locale"}},
        ]
        mgr.delete_memory.return_value = True

        with patch(
            "cogniverse_runtime.routers.tenant.Mem0MemoryManager", return_value=mgr
        ):
            resp = client.delete("/acme/memories?category=ui")

        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "cleared"
        assert data["category"] == "ui"
        assert data["deleted"] == 1
        mgr.delete_memory.assert_called_once_with(
            memory_id="m1",
            tenant_id="acme:acme",
            agent_name="_user_memories",
        )

    def test_clear_by_category_deletes_every_match_past_the_page(self, tenant_client):
        """Category clear must delete every match, not just the first page.

        An enumerate-then-filter clear over the store's capped 100-row page
        deletes only the matches on that page and reports success — the tail
        survives. The clear must walk the whole partition.
        """
        client, _ = tenant_client
        rows = [
            {"id": f"m{i}", "memory": "x", "metadata": {"category": "ui"}}
            for i in range(130)
        ]
        mgr = _CappedUserMemory(rows)

        with patch(
            "cogniverse_runtime.routers.tenant.Mem0MemoryManager", return_value=mgr
        ):
            resp = client.delete("/acme/memories?category=ui")

        assert resp.status_code == 200
        assert resp.json()["deleted"] == 130
        assert set(mgr.deleted) == {f"m{i}" for i in range(130)}

    def test_list_by_category_returns_every_match_past_the_page(self, tenant_client):
        """Listing a category must surface every match past the page cap."""
        client, _ = tenant_client
        rows = [
            {
                "id": f"m{i}",
                "memory": "x",
                "metadata": {"category": "ui"},
                "created_at": "2024-01-01",
            }
            for i in range(130)
        ]
        mgr = _CappedUserMemory(rows)

        with patch(
            "cogniverse_runtime.routers.tenant.Mem0MemoryManager", return_value=mgr
        ):
            resp = client.get("/acme/memories?type=preference&category=ui&limit=200")

        assert resp.status_code == 200
        assert resp.json()["count"] == 130


class _CappedUserMemory:
    """Partition-faithful user-memory store: an unfiltered read returns the
    store's capped 100-row page unless the caller walks the whole partition
    (``limit=None``). ``delete_memory`` removes a row so a re-read shrinks.
    """

    _PAGE = 100

    def __init__(self, rows):
        self.memory = object()  # already initialized
        self._rows = {r["id"]: r for r in rows}
        self.deleted: List[str] = []

    def get_all_memories(self, tenant_id, agent_name, filters=None, limit=_PAGE, **kw):
        live = [r for rid, r in self._rows.items() if rid not in self.deleted]
        if limit is not None:
            live = live[:limit]
        return live

    def delete_memory(self, memory_id, tenant_id, agent_name):
        self.deleted.append(memory_id)
        return True


@pytest.mark.unit
@pytest.mark.ci_fast
class TestMemoryAwareMixinInstructions:
    def _build_mixin(self, tenant_id: str = "acme"):
        from cogniverse_agents.memory_aware_mixin import MemoryAwareMixin

        class FakeAgent(MemoryAwareMixin):
            def __init__(self):
                self.memory_manager = MagicMock()
                self.memory_manager.memory = MagicMock()
                self._memory_agent_name = "test_agent"
                # Same call production dispatch uses: sets the request-scoped
                # tenant ContextVar (which _current_memory_tenant_id prefers)
                # plus the instance attribute.
                self.set_tenant_for_context(tenant_id)
                self._memory_initialized = True

        return FakeAgent()

    def test_instructions_injected_before_strategies(self):
        agent = self._build_mixin()

        with (
            patch.object(agent, "get_relevant_context", return_value=None),
            patch.object(
                agent, "get_strategies", return_value="## Learned Strategies\n- Try A"
            ),
            patch.object(
                agent,
                "_get_tenant_instructions",
                return_value=("Be concise.", "loaded"),
            ),
        ):
            result = agent.inject_context_into_prompt("Base prompt", "test query")

        assert "Tenant Instructions" in result
        assert "Be concise." in result
        assert result.index("Tenant Instructions") < result.index("Learned Strategies")

    def test_no_instructions_does_not_add_section(self):
        agent = self._build_mixin()

        with (
            patch.object(agent, "get_relevant_context", return_value=None),
            patch.object(agent, "get_strategies", return_value=None),
            patch.object(
                agent,
                "_get_tenant_instructions",
                return_value=(None, "none"),
            ),
        ):
            result = agent.inject_context_into_prompt("Base prompt", "test query")

        assert result == "Base prompt"
        assert "Tenant Instructions" not in result

    @staticmethod
    def _agent_with_stored_instructions(text):
        from cogniverse_agents.memory_aware_mixin import MemoryAwareMixin
        from cogniverse_foundation.config.manager import ConfigManager
        from cogniverse_sdk.interfaces.config_store import ConfigScope
        from tests.utils.memory_store import InMemoryConfigStore

        class FakeAgent(MemoryAwareMixin):
            def __init__(self):
                self.memory_manager = None
                self._memory_agent_name = "a"
                # Same call production dispatch uses: sets the request-scoped
                # tenant ContextVar (which _current_memory_tenant_id prefers)
                # plus the instance attribute.
                self.set_tenant_for_context("acme")
                self._memory_initialized = False

        agent = FakeAgent()
        store = InMemoryConfigStore()
        store.initialize()
        cm = ConfigManager(store=store)
        if text is not None:
            cm.set_config_value(
                tenant_id="acme",
                scope=ConfigScope.SYSTEM,
                service="tenant_instructions",
                config_key="system_prompt",
                config_value={"text": text, "updated_at": "2024-01-01"},
            )
        # The mixin reuses the dispatcher-injected config manager (or the process
        # singleton) rather than building a fresh one per call — inject it.
        agent._config_manager = cm
        return agent, store

    def test_get_tenant_instructions_returns_text_from_config(self):
        agent, _ = self._agent_with_stored_instructions("Always be helpful.")

        result = agent._get_tenant_instructions()

        assert result == ("Always be helpful.", "loaded")

    def test_get_tenant_instructions_returns_none_on_error(self):
        agent, store = self._agent_with_stored_instructions("Always be helpful.")

        def failing_get(*args, **kwargs):
            raise RuntimeError("store unavailable")

        store.get_config = failing_get

        result = agent._get_tenant_instructions()

        assert result == (None, "unavailable")

    def test_get_tenant_instructions_returns_none_for_empty_text(self):
        agent, _ = self._agent_with_stored_instructions("")

        result = agent._get_tenant_instructions()

        assert result == (None, "none")


@pytest.mark.unit
@pytest.mark.ci_fast
class TestCreateJob:
    def test_stores_job_and_returns_created(self, tenant_client):
        client, cm = tenant_client
        resp = client.post(
            "/acme/jobs",
            json={
                "name": "weekly_ai_search",
                "schedule": "0 9 * * 1",
                "query": "latest AI research papers",
                "post_actions": ["save to wiki", "send me a summary on Telegram"],
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["name"] == "weekly_ai_search"
        assert data["schedule"] == "0 9 * * 1"
        assert data["query"] == "latest AI research papers"
        assert data["post_actions"] == ["save to wiki", "send me a summary on Telegram"]
        assert data["status"] == "created"
        assert "job_id" in data
        assert data["created_at"]

        cm.set_config_value.assert_called_once()
        call_kwargs = cm.set_config_value.call_args.kwargs
        assert call_kwargs["tenant_id"] == "acme"
        assert call_kwargs["service"] == "tenant_jobs"
        stored = call_kwargs["config_value"]
        assert stored["name"] == "weekly_ai_search"
        assert stored["query"] == "latest AI research papers"

    def test_job_id_is_set_in_stored_config(self, tenant_client):
        client, cm = tenant_client
        resp = client.post(
            "/acme/jobs",
            json={"name": "daily_check", "schedule": "0 8 * * *", "query": "news"},
        )
        assert resp.status_code == 200
        job_id = resp.json()["job_id"]
        assert job_id
        stored = cm.set_config_value.call_args.kwargs["config_value"]
        assert stored["job_id"] == job_id

    def test_no_argo_url_skips_workflow_submit(self, tenant_client):
        """When no workflow api_url is configured, no HTTP call is made."""
        client, cm = tenant_client
        _configure_workflow(api_url=None)
        resp = client.post(
            "/acme/jobs",
            json={"name": "test", "schedule": "0 9 * * 1", "query": "test query"},
        )
        assert resp.status_code == 200

    def test_argo_url_set_submits_cron_workflow(self, tenant_client):
        """When the workflow api_url is configured, _submit_cron_workflow runs."""
        client, cm = tenant_client
        _configure_workflow(api_url="http://argo-server:2746")
        with patch(
            "cogniverse_runtime.routers.tenant._submit_cron_workflow",
            new_callable=AsyncMock,
        ) as mock_submit:
            resp = client.post(
                "/acme/jobs",
                json={
                    "name": "test",
                    "schedule": "0 9 * * 1",
                    "query": "test query",
                },
            )
            assert resp.status_code == 200
            mock_submit.assert_awaited_once()
            manifest = mock_submit.call_args[0][0]
            assert manifest["kind"] == "CronWorkflow"
            assert manifest["spec"]["schedule"] == "0 9 * * 1"
            assert (
                manifest["spec"]["workflowSpec"]["workflowTemplateRef"]["name"]
                == "cogniverse-job-runner"
            )


@pytest.mark.unit
@pytest.mark.ci_fast
class TestListJobs:
    def test_returns_jobs_from_config_store(self, tenant_client):
        client, cm = tenant_client

        job_data = {
            "job_id": "abc12345",
            "name": "weekly_search",
            "schedule": "0 9 * * 1",
            "query": "AI papers",
            "post_actions": ["summarize"],
            "created_at": "2024-01-01T00:00:00+00:00",
        }
        entry = MagicMock()
        entry.config_value = job_data
        cm.store.list_configs.return_value = [entry]

        resp = client.get("/acme/jobs")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["jobs"]) == 1
        j = data["jobs"][0]
        assert j["job_id"] == "abc12345"
        assert j["name"] == "weekly_search"
        assert j["post_actions"] == ["summarize"]

    def test_empty_list_when_no_jobs(self, tenant_client):
        client, cm = tenant_client
        cm.store.list_configs.return_value = []

        resp = client.get("/acme/jobs")
        assert resp.status_code == 200
        assert resp.json()["jobs"] == []

    def test_skips_entries_without_job_id(self, tenant_client):
        client, cm = tenant_client
        entry_bad = MagicMock()
        entry_bad.config_value = {"some": "other_config"}
        entry_good = MagicMock()
        entry_good.config_value = {
            "job_id": "good1",
            "name": "ok",
            "schedule": "* * * * *",
            "query": "q",
            "post_actions": [],
            "created_at": None,
        }
        cm.store.list_configs.return_value = [entry_bad, entry_good]

        resp = client.get("/acme/jobs")
        assert resp.status_code == 200
        assert len(resp.json()["jobs"]) == 1
        assert resp.json()["jobs"][0]["job_id"] == "good1"


@pytest.mark.unit
@pytest.mark.ci_fast
class TestDeleteJob:
    def test_deletes_existing_job(self, tenant_client):
        client, cm = tenant_client
        cm.get_config_value.return_value = {
            "job_id": "abc12345",
            "name": "test",
            "schedule": "0 9 * * 1",
            "query": "q",
            "post_actions": [],
        }

        resp = client.delete("/acme/jobs/abc12345")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "deleted"
        assert data["job_id"] == "abc12345"

        cm.set_config_value.assert_called()
        last_call = cm.set_config_value.call_args
        assert last_call.kwargs["config_value"]["deleted"] is True

    def test_404_when_job_not_found(self, tenant_client):
        client, cm = tenant_client
        cm.get_config_value.return_value = None

        resp = client.delete("/acme/jobs/nonexistent")
        assert resp.status_code == 404


@pytest.mark.unit
@pytest.mark.ci_fast
class TestJobExecutor:
    def test_calls_gateway_agent_with_query(self):
        """job_executor._call_agent sends the right payload to gateway_agent."""
        import asyncio

        from cogniverse_runtime.job_executor import _call_agent

        mock_response = MagicMock()
        mock_response.json.return_value = {"message": "here are the results"}
        mock_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)

        result = asyncio.run(
            _call_agent(
                mock_client, "http://localhost:28000", "acme", "latest AI papers"
            )
        )

        mock_client.post.assert_awaited_once()
        call_args = mock_client.post.call_args
        assert call_args[0][0] == (
            "http://localhost:28000/agents/gateway_agent/process"
        )
        payload = call_args[1]["json"]
        assert payload["query"] == "latest AI papers"
        # agent_name is a required AgentTask body field (422 without it).
        assert payload["agent_name"] == "gateway_agent"
        # tenant_id MUST be inside context (the AgentTask contract); a top-level
        # tenant_id is silently dropped by the model and the dispatch 400s.
        assert payload["context"] == {"tenant_id": "acme"}
        assert "tenant_id" not in payload

        assert result == "here are the results"

    def test_passes_the_previous_text_to_an_answer_agent_as_its_item(self):
        """A prior-step result reaches the answer agent as the one item it
        works on (context stays a dict)."""
        import asyncio

        from cogniverse_runtime.job_executor import _call_agent

        mock_response = MagicMock()
        mock_response.json.return_value = {"message": "summarized results"}
        mock_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        item = {
            "title": "latest AI papers",
            "content_type": "text",
            "description": "previous result text",
            "score": 1.0,
        }

        asyncio.run(
            _call_agent(
                mock_client,
                "http://localhost:28000",
                "acme",
                "summarize this",
                agent_name="summarizer_agent",
                items=[item],
            )
        )

        assert mock_client.post.call_args[0][0] == (
            "http://localhost:28000/agents/summarizer_agent/process"
        )
        assert mock_client.post.call_args[1]["json"] == {
            "agent_name": "summarizer_agent",
            "query": "summarize this",
            "context": {"tenant_id": "acme", "search_results": [item]},
        }

    def test_pure_delivery_detected(self):
        """Pure delivery actions skip agent processing."""
        from cogniverse_runtime.job_executor import _is_pure_delivery

        assert _is_pure_delivery("save to wiki") is True
        assert _is_pure_delivery("send on telegram") is True
        assert _is_pure_delivery("notify me") is True
        assert _is_pure_delivery("summarize and save to wiki") is False
        assert _is_pure_delivery("create a report and send on telegram") is False

    def test_run_job_reads_the_canonicalized_job_key(self, monkeypatch):
        """run_job must find a job created through the manager when the
        CronWorkflow hands it the same raw tenant id the create route
        received — the write canonicalizes, so a raw store read misses the
        key and every scheduled run dies with "not found"."""
        import asyncio
        import json

        import httpx as _httpx

        from cogniverse_foundation.config import utils as config_utils
        from cogniverse_foundation.config.manager import ConfigManager
        from cogniverse_foundation.config.unified_config import SystemConfig
        from cogniverse_runtime import job_executor
        from cogniverse_sdk.interfaces.config_store import ConfigScope
        from tests.utils.memory_store import InMemoryConfigStore

        store = InMemoryConfigStore()
        store.initialize()
        cm = ConfigManager(store=store)

        sys_cfg = SystemConfig()
        sys_cfg.inference_service_urls["vllm_omni_embed"] = "http://omni"
        cm.set_system_config(sys_cfg)

        cm.set_config_value(
            tenant_id="jobexec",
            scope=ConfigScope.SYSTEM,
            service="tenant_jobs",
            config_key="job_j1",
            config_value={
                "job_id": "j1",
                "query": "latest papers",
                "post_actions": [],
            },
        )

        monkeypatch.setattr(config_utils, "create_default_config_manager", lambda: cm)

        requests = []

        def _handler(request):
            requests.append(request)
            return _httpx.Response(200, json={"message": "done"})

        real_async_client = _httpx.AsyncClient

        def _client_factory(*args, **kwargs):
            kwargs["transport"] = _httpx.MockTransport(_handler)
            return real_async_client(*args, **kwargs)

        monkeypatch.setattr(job_executor.httpx, "AsyncClient", _client_factory)

        asyncio.run(job_executor.run_job("j1", "jobexec", "http://runtime"))

        assert len(requests) == 1
        assert requests[0].url.path == "/agents/gateway_agent/process"
        payload = json.loads(requests[0].content)
        assert payload["query"] == "latest papers"
        assert payload["context"] == {"tenant_id": "jobexec"}


PREVIOUS_TEXT = (
    "Two papers on late interaction retrieval came out this week.\n"
    "Sources:\n[1] [document] colbert_notes.md"
)
SUMMARY = "Late interaction retrieval had two new papers."


@pytest.mark.integration
class TestJobExecutorRoundTrip:
    """A job's follow-up through the real ``/agents/{name}/process`` route,
    the real dispatcher and the real answer agent, whose LM answers over
    HTTP. The previous step's text is what the agent's LM reads, and the
    agent's answer is what is delivered."""

    @pytest.fixture
    def served(self, tmp_path, monkeypatch, _default_telemetry_singleton):
        import httpx

        import cogniverse_foundation.telemetry.manager as telemetry_manager_module
        from cogniverse_core.registries.agent_registry import (
            AgentEndpoint,
            AgentRegistry,
        )
        from cogniverse_foundation.config.manager import ConfigManager
        from cogniverse_foundation.telemetry.config import TelemetryConfig
        from cogniverse_foundation.telemetry.manager import TelemetryManager
        from cogniverse_runtime import job_executor
        from cogniverse_runtime.agent_dispatcher import AgentDispatcher
        from cogniverse_runtime.routers import agents
        from tests.utils.llm_endpoint_stub import serve_llm_endpoint
        from tests.utils.memory_store import InMemoryConfigStore

        TelemetryManager.reset()
        telemetry_manager_module._telemetry_manager = TelemetryManager(
            TelemetryConfig(enabled=False)
        )
        store = InMemoryConfigStore()
        store.initialize()
        config_manager = ConfigManager(store=store)
        registry = AgentRegistry(tenant_id="acme:acme", config_manager=config_manager)
        for name, capability in (
            ("summarizer_agent", "summarization"),
            ("detailed_report_agent", "detailed_report"),
        ):
            registry.register_agent(
                AgentEndpoint(
                    name=name, url="http://runtime.test", capabilities=[capability]
                )
            )
        monkeypatch.setattr(job_executor, "_detect_deliveries", lambda *a: ["wiki"])
        monkeypatch.setattr(
            AgentDispatcher, "_init_agent_memory", lambda *a, **kw: None
        )
        delivered: list = []

        async def follow_up(action: str, lm_answer, *, lm_down: bool = False):
            lm = serve_llm_endpoint(
                model="recorded", context_window=8192, reply=lm_answer
            )
            follow_up.lm = lm
            config = json.loads(
                (
                    Path(__file__).resolve().parents[3] / "configs" / "config.json"
                ).read_text()
            )
            config["llm_config"] = {
                "primary": {
                    "model": "openai/recorded",
                    "api_base": "http://127.0.0.1:9/v1" if lm_down else lm.api_base,
                    "api_key": "not-required",
                    "num_retries": 0,
                }
            }
            config_file = tmp_path / "config.json"
            config_file.write_text(json.dumps(config))
            monkeypatch.setenv("COGNIVERSE_CONFIG", str(config_file))
            app = FastAPI()
            app.include_router(agents.router, prefix="/agents")

            @app.post("/wiki/save")
            async def _wiki(body: dict):
                delivered.append(body)
                return {"slug": "weekly-news"}

            agents._dispatcher = AgentDispatcher(
                agent_registry=registry,
                config_manager=config_manager,
                schema_loader=None,
            )
            try:
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://test"
                ) as client:
                    step = await job_executor._execute_action(
                        client,
                        "http://test",
                        "acme:acme",
                        action,
                        "weekly news",
                        job_executor.Step(PREVIOUS_TEXT),
                        None,
                    )
                    return step.text
            finally:
                agents._dispatcher = None
                lm.close()

        follow_up.delivered = delivered
        return follow_up

    @staticmethod
    def _lm_inputs(request: dict) -> dict:
        """The ``content`` and ``query`` inputs of one LM request."""
        user = request["messages"][-1]["content"]
        return {
            name: re.search(
                rf"\[\[ ## {name} ## \]\]\n(.*?)\n\n\[\[ ## ", user, re.DOTALL
            ).group(1)
            for name in ("content", "query")
        }

    def test_a_summary_of_the_previous_text_is_what_is_saved(self, served):
        import asyncio

        answer = (
            "[[ ## reasoning ## ]]\none item\n\n"
            f"[[ ## summary ## ]]\n{SUMMARY}\n\n"
            "[[ ## key_points ## ]]\ntwo papers, late interaction\n\n"
            "[[ ## confidence_score ## ]]\n0.9\n\n[[ ## completed ## ]]"
        )
        result = asyncio.run(served("summarize and save to wiki", answer))

        assert [
            self._lm_inputs(request)
            for request in served.lm.posted("/v1/chat/completions")
        ] == [
            {
                "content": (
                    f"- weekly news (text, relevance 1.00): {PREVIOUS_TEXT}\n"
                    "Key themes: text_content"
                ),
                "query": "summarize and save to wiki",
            }
        ]
        assert result == SUMMARY
        assert [
            (saved["query"], saved["response"], saved["tenant_id"])
            for saved in served.delivered
        ] == [("weekly news", {"answer": SUMMARY}, "acme:acme")]

    def test_a_report_from_the_previous_text_is_what_is_saved(self, served):
        import asyncio

        answer = json.dumps(
            {
                "executive_summary": "Two papers moved late interaction.",
                "key_findings": ["both use ColBERT"],
                "recommendations": ["read both"],
            }
        )
        action = "create a detailed report and save to wiki"
        result = asyncio.run(served(action, answer))

        assert [
            self._lm_inputs(request)
            for request in served.lm.posted("/v1/chat/completions")
        ] == [
            {
                "content": (
                    "Total Results: 1\n"
                    f"- weekly news (text, score: 1.00): {PREVIOUS_TEXT}"
                ),
                "query": action,
            }
        ]
        assert result == (
            "Two papers moved late interaction.\n\n"
            "Key findings:\n- both use ColBERT\n\n"
            "Recommendations:\n- read both\n\n"
            "About the results:\n"
            "- Content Analysis: Analyzed 1 results\n"
            "- Patterns Identified: 1 patterns detected\n"
            "- Technical Analysis: 1 technical aspects identified"
        )
        assert [saved["response"] for saved in served.delivered] == [{"answer": result}]

    def test_an_lm_that_is_down_fails_the_follow_up_and_saves_nothing(self, served):
        import asyncio

        import httpx

        with pytest.raises(httpx.HTTPStatusError) as raised:
            asyncio.run(served("summarize and save to wiki", "", lm_down=True))

        detail = raised.value.response.json()["detail"]
        assert (
            raised.value.response.status_code,
            str(raised.value.request.url),
            detail["error"],
            detail["agent"],
        ) == (
            503,
            "http://test/agents/summarizer_agent/process",
            "llm_unavailable",
            "summarizer_agent",
        )
        assert served.lm.received == []
        assert served.delivered == []


@pytest.mark.unit
@pytest.mark.ci_fast
class TestWorkflowSettingsFromEnvironment:
    """``WorkflowSettings.from_environment`` reads the deployment env vars; the
    tenant router reads them via ``get_workflow_settings`` to submit jobs."""

    def test_reads_api_url_and_namespace(self, monkeypatch):
        monkeypatch.setenv("WORKFLOW_API_URL", "http://argo-server:2746")
        monkeypatch.setenv("WORKFLOW_NAMESPACE", "production")
        s = WorkflowSettings.from_environment()
        assert s.api_url == "http://argo-server:2746"
        assert s.namespace == "production"

    def test_api_url_none_when_missing(self, monkeypatch):
        monkeypatch.delenv("WORKFLOW_API_URL", raising=False)
        monkeypatch.delenv("WORKFLOW_NAMESPACE", raising=False)
        s = WorkflowSettings.from_environment()
        assert s.api_url is None
        assert s.namespace == "cogniverse"

    def test_empty_string_api_url_is_none(self, monkeypatch):
        monkeypatch.setenv("WORKFLOW_API_URL", "")
        assert WorkflowSettings.from_environment().api_url is None

    def test_reads_service_account_and_templates(self, monkeypatch):
        monkeypatch.setenv("RUNTIME_SERVICE_ACCOUNT", "cogniverse-runner")
        monkeypatch.setenv("JOB_WORKFLOW_TEMPLATE", "cv-job")
        monkeypatch.setenv("OPTIMIZATION_WORKFLOW_TEMPLATE", "cv-opt")
        s = WorkflowSettings.from_environment()
        assert s.service_account == "cogniverse-runner"
        assert s.job_template == "cv-job"
        assert s.optimization_template == "cv-opt"

    def test_service_account_defaults_when_missing(self, monkeypatch):
        monkeypatch.delenv("RUNTIME_SERVICE_ACCOUNT", raising=False)
        assert WorkflowSettings.from_environment().service_account == "default"

    @pytest.mark.parametrize(
        ("value", "modes"),
        [
            ("router-adapter", frozenset({"router-adapter"})),
            (" router-adapter, other ,", frozenset({"router-adapter", "other"})),
            ("", frozenset()),
            (None, frozenset()),
        ],
    )
    def test_reads_the_gpu_modes(self, monkeypatch, value, modes):
        if value is None:
            monkeypatch.delenv("OPTIMIZATION_GPU_MODES", raising=False)
        else:
            monkeypatch.setenv("OPTIMIZATION_GPU_MODES", value)
        assert WorkflowSettings.from_environment().gpu_modes == modes

    def test_round_trip_configured_then_post_submits(self, tenant_client):
        client, _cm = tenant_client
        _configure_workflow(api_url="http://argo-server:2746")
        with patch(
            "cogniverse_runtime.routers.tenant._submit_cron_workflow",
            new_callable=AsyncMock,
        ) as mock_submit:
            resp = client.post(
                "/acme/jobs",
                json={"name": "n", "schedule": "0 8 * * *", "query": "q"},
            )
            assert resp.status_code == 200
            mock_submit.assert_awaited_once()
            assert mock_submit.call_args[0][0]["kind"] == "CronWorkflow"

    def test_round_trip_unconfigured_then_post_skips(self, tenant_client):
        client, _cm = tenant_client
        _configure_workflow(api_url=None)
        with patch(
            "cogniverse_runtime.routers.tenant._submit_cron_workflow",
            new_callable=AsyncMock,
        ) as mock_submit:
            resp = client.post(
                "/acme/jobs",
                json={"name": "n", "schedule": "0 8 * * *", "query": "q"},
            )
            assert resp.status_code == 200
            mock_submit.assert_not_awaited()


@pytest.fixture
def argo_configured_client(mock_config_manager):
    """TestClient with Argo configured so /optimize endpoints are live."""
    tenant.set_config_manager(mock_config_manager)
    _configure_workflow(
        api_url="http://argo.test:2746",
        namespace="cogniverse",
    )
    app = FastAPI()
    app.include_router(tenant.router)
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            yield client
    finally:
        _configure_workflow(api_url=None, namespace="cogniverse")


@pytest.mark.unit
@pytest.mark.ci_fast
class TestBuildOptimizationWorkflowManifest:
    """Manifest builder produces a runnable one-off Workflow spec."""

    def test_manifest_shape_and_ttl(self):
        _configure_workflow(
            api_url="http://argo.test:2746",
            namespace="cogniverse",
        )
        try:
            manifest = tenant._build_optimization_workflow_manifest(
                tenant_id="acme", mode="simba", namespace="cogniverse"
            )
        finally:
            _configure_workflow(api_url=None, namespace="cogniverse")

        assert manifest["apiVersion"] == "argoproj.io/v1alpha1"
        assert manifest["kind"] == "Workflow"
        assert manifest["metadata"]["generateName"] == "manual-optimize-simba-"
        assert manifest["metadata"]["namespace"] == "cogniverse"

        labels = manifest["metadata"]["labels"]
        assert labels["cogniverse.ai/trigger"] == "manual"
        assert labels["cogniverse.ai/mode"] == "simba"
        assert labels["cogniverse.ai/tenant"] == "acme"

        ttl = manifest["spec"]["ttlStrategy"]
        assert ttl["secondsAfterCompletion"] == 3600
        assert ttl["secondsAfterSuccess"] == 3600
        assert ttl["secondsAfterFailure"] == 3600

    def test_manifest_sets_service_account_name(self):
        """Workflow pods must run under the configured runtime SA so Argo
        Emissary has RBAC to post ``workflowtaskresults``. Without it Argo
        marks otherwise-successful Workflows as ``Error``."""
        _configure_workflow(
            api_url="http://argo.test:2746",
            namespace="cogniverse",
            service_account="cogniverse",
        )
        try:
            manifest = tenant._build_optimization_workflow_manifest(
                tenant_id="acme", mode="simba", namespace="cogniverse"
            )
        finally:
            _configure_workflow(api_url=None, namespace="cogniverse")

        assert manifest["spec"]["serviceAccountName"] == "cogniverse"

    def test_manifest_falls_back_to_default_sa_when_unconfigured(self):
        """Local/dev/unit-test callers that never set the SA get a sane
        fallback — the Workflow still serialises."""
        _configure_workflow(
            api_url="http://argo.test:2746",
            namespace="cogniverse",
            service_account="default",
        )
        try:
            manifest = tenant._build_optimization_workflow_manifest(
                tenant_id="acme", mode="simba", namespace="cogniverse"
            )
        finally:
            _configure_workflow(api_url=None, namespace="cogniverse")

        assert manifest["spec"]["serviceAccountName"] == "default"

    def test_tenant_label_sanitized_for_k8s(self):
        """K8s labels reject ``:`` (and other chars common in tenant IDs).
        The tenant label must be sanitized, while the CLI arg preserves
        the raw ID so the optimizer loads the right tenant config."""
        _configure_workflow(
            api_url="http://argo.test:2746",
            namespace="cogniverse",
        )
        try:
            manifest = tenant._build_optimization_workflow_manifest(
                tenant_id="flywheel_org:production",
                mode="simba",
                namespace="cogniverse",
            )
        finally:
            _configure_workflow(api_url=None, namespace="cogniverse")

        label = manifest["metadata"]["labels"]["cogniverse.ai/tenant"]
        assert ":" not in label
        assert label == "flywheel_org-production"
        # The template argument still carries the original tenant_id — the
        # optimizer needs it unmodified to resolve config / Phoenix project.
        params = {
            p["name"]: p["value"] for p in manifest["spec"]["arguments"]["parameters"]
        }
        assert params["tenant-id"] == "flywheel_org:production"

    def test_sanitize_label_value_edge_cases(self):
        assert tenant._sanitize_label_value("acme") == "acme"
        assert tenant._sanitize_label_value("acme:prod") == "acme-prod"
        assert tenant._sanitize_label_value(":::") == "unknown"
        assert tenant._sanitize_label_value("_leading-trail.") == "leading-trail"
        assert len(tenant._sanitize_label_value("x" * 100)) == 63

    def test_manifest_references_workflow_template_with_arguments(self):
        """The runtime delegates container spec to the cluster-installed
        WorkflowTemplate. What the runtime owns is the Workflow's identity
        (name, labels, TTL, SA) and the arguments passed to the template."""
        _configure_workflow(
            api_url="http://argo.test:2746",
            namespace="cogniverse",
        )
        try:
            manifest = tenant._build_optimization_workflow_manifest(
                tenant_id="acme:prod", mode="gateway-thresholds", namespace="ns1"
            )
        finally:
            _configure_workflow(api_url=None, namespace="cogniverse")

        spec = manifest["spec"]
        assert spec["workflowTemplateRef"] == {
            "name": "cogniverse-optimization-runner",
        }
        # Container image / env / resources live in the WorkflowTemplate now,
        # not the submitted Workflow.
        assert "templates" not in spec
        assert "entrypoint" not in spec

        params = {p["name"]: p["value"] for p in spec["arguments"]["parameters"]}
        assert params == {
            "mode": "gateway-thresholds",
            "tenant-id": "acme:prod",
            "lookback-hours": "48",
        }

    def test_manifest_template_ref_uses_configured_name(self):
        """The manifest references the workflow template name from settings."""
        _configure_workflow(
            api_url="http://argo.test:2746",
            namespace="cogniverse",
        )
        try:
            manifest = tenant._build_optimization_workflow_manifest(
                tenant_id="t", mode="profile", namespace="cogniverse"
            )
        finally:
            _configure_workflow(api_url=None, namespace="cogniverse")
        # Must match the WorkflowTemplate metadata.name produced by
        # charts/cogniverse/templates/optimization-workflow-template.yaml
        # (which uses include "cogniverse.fullname" = release name).
        assert (
            manifest["spec"]["workflowTemplateRef"]["name"]
            == "cogniverse-optimization-runner"
        )


@pytest.mark.unit
@pytest.mark.ci_fast
class TestPostManualOptimize:
    """Real FastAPI route → dispatcher → manifest → Argo POST, happy + error paths."""

    def test_submits_workflow_with_correct_body(self, argo_configured_client):
        """Happy path: route calls Argo POST /workflows with a Workflow manifest
        carrying the selected mode + tenant, and returns the name Argo assigned."""
        client = argo_configured_client
        captured: Dict[str, Any] = {}

        async def fake_post(self, url, json=None, **kwargs):
            captured["url"] = url
            captured["body"] = json
            resp = MagicMock()
            resp.status_code = 201
            resp.json = MagicMock(
                return_value={"metadata": {"name": "manual-optimize-simba-abcde"}}
            )
            return resp

        with patch("httpx.AsyncClient.post", new=fake_post):
            resp = client.post("/acme/optimize", json={"mode": "simba"})

        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["workflow_name"] == "manual-optimize-simba-abcde"
        assert data["namespace"] == "cogniverse"
        assert data["mode"] == "simba"
        assert (
            data["status_url"]
            == "/admin/tenant/acme/optimize/runs/manual-optimize-simba-abcde"
        )

        # Argo contract: endpoint + manifest wrapping
        assert captured["url"] == "http://argo.test:2746/api/v1/workflows/cogniverse"
        assert "workflow" in captured["body"]
        submitted = captured["body"]["workflow"]
        assert submitted["kind"] == "Workflow"
        assert submitted["metadata"]["labels"]["cogniverse.ai/mode"] == "simba"
        assert submitted["metadata"]["labels"]["cogniverse.ai/tenant"] == "acme"

    def test_rejects_unknown_mode(self, argo_configured_client):
        resp = argo_configured_client.post(
            "/acme/optimize", json={"mode": "not-a-real-mode"}
        )
        assert resp.status_code == 400
        detail = resp.json()["detail"]
        assert "not-a-real-mode" in detail
        assert "entity-extraction" in detail  # shows supported list

    def test_503_when_argo_not_configured(self, mock_config_manager):
        tenant.set_config_manager(mock_config_manager)
        _configure_workflow(api_url=None, namespace="cogniverse")
        app = FastAPI()
        app.include_router(tenant.router)
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.post("/acme/optimize", json={"mode": "simba"})
        assert resp.status_code == 503
        assert "Argo" in resp.json()["detail"]

    def test_502_when_argo_returns_error(self, argo_configured_client):
        client = argo_configured_client

        async def fake_post(self, url, json=None, **kwargs):
            resp = MagicMock()
            resp.status_code = 500
            resp.text = "internal server error"
            return resp

        with patch("httpx.AsyncClient.post", new=fake_post):
            resp = client.post("/acme/optimize", json={"mode": "simba"})
        assert resp.status_code == 502
        assert resp.json() == {
            "detail": {
                "error": "argo_rejected",
                "message": "Argo rejected the Workflow submit (HTTP 500).",
                "upstream_status": 500,
            }
        }
        assert "internal server error" not in resp.text

    def test_502_when_argo_returns_no_workflow_name(self, argo_configured_client):
        """Defensive: if Argo accepts but omits the assigned name, fail loud."""
        client = argo_configured_client

        async def fake_post(self, url, json=None, **kwargs):
            resp = MagicMock()
            resp.status_code = 201
            resp.json = MagicMock(return_value={"metadata": {}})
            return resp

        with patch("httpx.AsyncClient.post", new=fake_post):
            resp = client.post("/acme/optimize", json={"mode": "simba"})
        assert resp.status_code == 502


# Real Argo Workflows the submit path creates always carry the tenant as a
# ``tenant-id`` spec argument; the status/cancel/retry endpoints read it to
# confirm ownership before acting. The stubs below (path tenant "acme") must
# reproduce that tag or the ownership guard 404s them.
_ACME_SPEC = {
    "spec": {"arguments": {"parameters": [{"name": "tenant-id", "value": "acme"}]}}
}


def _acme_get_stub(status_code=200, status=None):
    """A fake ``httpx.AsyncClient.get`` returning an acme-owned Workflow so the
    cancel/retry ownership guard passes (or a 4xx/5xx when status_code is set)."""

    async def fake_get(self, url, **kwargs):
        resp = MagicMock()
        resp.status_code = status_code
        resp.text = "not found"
        resp.json = MagicMock(
            return_value={**_ACME_SPEC, "status": status or {"phase": "Running"}}
        )
        return resp

    return fake_get


@pytest.mark.unit
@pytest.mark.ci_fast
class TestGetManualOptimizeStatus:
    """GET status proxies the Argo workflow phase + timestamps."""

    def test_extracts_phase_and_timestamps(self, argo_configured_client):
        client = argo_configured_client

        async def fake_get(self, url, **kwargs):
            assert url == "http://argo.test:2746/api/v1/workflows/cogniverse/wf-abc"
            resp = MagicMock()
            resp.status_code = 200
            resp.json = MagicMock(
                return_value={
                    **_ACME_SPEC,
                    "status": {
                        "phase": "Succeeded",
                        "startedAt": "2025-01-01T12:00:00Z",
                        "finishedAt": "2025-01-01T12:04:00Z",
                        "message": "ok",
                    },
                }
            )
            return resp

        with patch("httpx.AsyncClient.get", new=fake_get):
            resp = client.get("/acme/optimize/runs/wf-abc")

        assert resp.status_code == 200
        data = resp.json()
        assert data["workflow_name"] == "wf-abc"
        assert data["phase"] == "Succeeded"
        assert data["started_at"] == "2025-01-01T12:00:00Z"
        assert data["finished_at"] == "2025-01-01T12:04:00Z"
        assert data["message"] == "ok"
        assert data["steps"] == {}

    def test_omitted_step_reads_as_skipped_not_succeeded(self, argo_configured_client):
        """A profile step Argo omitted (no ground truth uploaded) must reach the
        UI as Skipped, not vanish inside a green workflow."""
        client = argo_configured_client

        async def fake_get(self, url, **kwargs):
            resp = MagicMock()
            resp.status_code = 200
            resp.json = MagicMock(
                return_value={
                    **_ACME_SPEC,
                    "status": {
                        "phase": "Succeeded",
                        "nodes": {
                            "wf-skip": {
                                "displayName": "optimize-all-agents",
                                "type": "Steps",
                                "phase": "Succeeded",
                            },
                            "wf-skip-1": {
                                "displayName": "entity-extraction",
                                "type": "Pod",
                                "phase": "Succeeded",
                            },
                            "wf-skip-2": {
                                "displayName": "profile-ground-truth",
                                "type": "Pod",
                                "phase": "Succeeded",
                            },
                            "wf-skip-3": {
                                "displayName": "profile",
                                "type": "Skipped",
                                "phase": "Omitted",
                            },
                            "wf-skip-4": {
                                "displayName": "workflow",
                                "type": "Pod",
                                "phase": "Running",
                            },
                        },
                    },
                }
            )
            return resp

        with patch("httpx.AsyncClient.get", new=fake_get):
            resp = client.get("/acme/optimize/runs/wf-skip")

        assert resp.status_code == 200
        assert resp.json()["steps"] == {
            "entity-extraction": "Succeeded",
            "profile-ground-truth": "Succeeded",
            "profile": "Skipped",
            "workflow": "Running",
        }

    @staticmethod
    def _outcome_node(name: str, document) -> dict:
        return {
            "displayName": name,
            "type": "Pod",
            "phase": "Succeeded",
            "outputs": {
                "parameters": [
                    {
                        "name": "outcome",
                        "value": document
                        if isinstance(document, str)
                        else json.dumps(document, indent=2),
                    }
                ]
            },
        }

    def test_each_step_reports_what_its_optimizer_decided(self, argo_configured_client):
        """A step that succeeded without compiling must read as skipped at the
        ceiling, with the scores, not as a bare Succeeded."""
        client = argo_configured_client
        skipped = {
            "status": "skipped",
            "reason": "served_score_at_ceiling",
            "served_score": 0.983,
            "skip_above_score": 0.95,
            "baseline_score": 0.9,
            "current_score": 0.983,
            "rollback_version": None,
            "spans_found": 120,
        }
        rolled_back = {**skipped, "current_score": 0.25, "rollback_version": 7}
        promoted = {
            "status": "success",
            "baseline_score": 0.5,
            "current_score": None,
            "candidate_score": 0.75,
            "decision": "promote",
            "version": 3,
        }
        triggered = {
            "search": {
                "status": "success",
                "training_examples": 4,
                "served": {
                    "served_agent": "search_agent",
                    "version": None,
                    "active": False,
                    "promoted": False,
                    "baseline_score": 0.9288,
                    "candidate_score": 0.9303,
                },
            },
            "summary": {
                "status": "skipped",
                "reason": "served_score_at_ceiling",
                "served_score": 0.96,
                "skip_above_score": 0.95,
                "training_examples": 6,
                "holdout_examples": 2,
                "negative_probes": 1,
            },
            "report": {"status": "failed", "error": "teacher endpoint down"},
            "strategies_distilled": 2,
            "post_optimization_eval": {"mrr": 0.5},
        }
        unified = {
            "status": "success",
            "module": "unified",
            "failed_steps": [],
            "results": {
                "entity-extraction": skipped,
                "workflow": {"status": "no_data", "spans_found": 0},
            },
        }

        async def fake_get(self, url, **kwargs):
            resp = MagicMock()
            resp.status_code = 200
            resp.json = MagicMock(
                return_value={
                    **_ACME_SPEC,
                    "status": {
                        "phase": "Succeeded",
                        "nodes": {
                            "wf": {
                                "displayName": "optimize-all-agents",
                                "type": "Steps",
                                "phase": "Succeeded",
                            },
                            "wf-1": self_outcome("simba", skipped),
                            "wf-2": self_outcome("profile", rolled_back),
                            "wf-3": self_outcome("entity-extraction", promoted),
                            "wf-4": self_outcome("triggered", triggered),
                            "wf-5": self_outcome("unified", unified),
                            "wf-6": self_outcome("killed", ""),
                            "wf-7": self_outcome("garbled", "{not json"),
                            "wf-8": self_outcome("scalar", "[1, 2]"),
                            "wf-9": {
                                "displayName": "workflow",
                                "type": "Pod",
                                "phase": "Running",
                            },
                        },
                    },
                }
            )
            return resp

        self_outcome = self._outcome_node
        with patch("httpx.AsyncClient.get", new=fake_get):
            resp = client.get("/acme/optimize/runs/wf")

        def outcome(**fields):
            return {
                "name": None,
                "status": "success",
                "reason": None,
                "decision": None,
                "served_score": None,
                "skip_above_score": None,
                "baseline_score": None,
                "current_score": None,
                "candidate_score": None,
                "rollback_version": None,
                "error": None,
                **fields,
            }

        at_ceiling = {
            "status": "skipped",
            "reason": "served_score_at_ceiling",
            "served_score": 0.983,
            "skip_above_score": 0.95,
            "baseline_score": 0.9,
            "current_score": 0.983,
        }
        assert resp.status_code == 200
        assert resp.json()["steps"] == {
            "simba": "Succeeded",
            "profile": "Succeeded",
            "entity-extraction": "Succeeded",
            "triggered": "Succeeded",
            "unified": "Succeeded",
            "killed": "Succeeded",
            "garbled": "Succeeded",
            "scalar": "Succeeded",
            "workflow": "Running",
        }
        assert resp.json()["step_outcomes"] == {
            "simba": [outcome(**at_ceiling)],
            "profile": [
                outcome(**{**at_ceiling, "current_score": 0.25, "rollback_version": 7})
            ],
            "entity-extraction": [
                outcome(decision="promote", baseline_score=0.5, candidate_score=0.75)
            ],
            "triggered": [
                outcome(
                    name="search",
                    decision="reject",
                    baseline_score=0.9288,
                    candidate_score=0.9303,
                ),
                outcome(
                    name="summary",
                    status="skipped",
                    reason="served_score_at_ceiling",
                    served_score=0.96,
                    skip_above_score=0.95,
                ),
                outcome(name="report", status="failed", error="teacher endpoint down"),
            ],
            "unified": [
                outcome(name="entity-extraction", **at_ceiling),
                outcome(name="workflow", status="no_data"),
            ],
        }

    def test_pending_workflow_has_no_timestamps(self, argo_configured_client):
        client = argo_configured_client

        async def fake_get(self, url, **kwargs):
            resp = MagicMock()
            resp.status_code = 200
            # Argo omits startedAt/finishedAt while pending; phase may also be missing.
            resp.json = MagicMock(return_value={**_ACME_SPEC, "status": {}})
            return resp

        with patch("httpx.AsyncClient.get", new=fake_get):
            resp = client.get("/acme/optimize/runs/wf-pending")
        assert resp.status_code == 200
        data = resp.json()
        assert data["phase"] is None
        assert data["started_at"] is None
        assert data["finished_at"] is None
        assert data["steps"] == {}

    def test_404_from_argo_propagates(self, argo_configured_client):
        client = argo_configured_client

        async def fake_get(self, url, **kwargs):
            resp = MagicMock()
            resp.status_code = 404
            resp.text = "not found"
            return resp

        with patch("httpx.AsyncClient.get", new=fake_get):
            resp = client.get("/acme/optimize/runs/missing")
        assert resp.status_code == 404

    def test_502_when_argo_returns_other_error(self, argo_configured_client):
        client = argo_configured_client

        async def fake_get(self, url, **kwargs):
            resp = MagicMock()
            resp.status_code = 500
            resp.text = "down"
            return resp

        with patch("httpx.AsyncClient.get", new=fake_get):
            resp = client.get("/acme/optimize/runs/wf1")
        assert resp.status_code == 502

    @pytest.mark.parametrize(
        ("case", "shutdown", "phase"),
        [
            ("cancelled_pending", "Terminate", "Cancelled"),
            ("cancelled_running", "Terminate", "Cancelled"),
            ("mixed", None, "Failed"),
            ("succeeded", None, "Succeeded"),
        ],
    )
    def test_a_run_that_was_shut_down_reads_as_cancelled(
        self, argo_configured_client, case, shutdown, phase
    ):
        """Argo ends a run cancelled while it waited on the mutex Succeeded
        (its step Skipped) and one cancelled while running Failed; both were
        shut down, which is what the operator did."""
        recorded = recorded_optimizer_run(case, "wf-recorded")

        async def fake_get(self, url, **kwargs):
            resp = MagicMock()
            resp.status_code = 200
            spec = {**_ACME_SPEC["spec"]}
            if shutdown:
                spec["shutdown"] = shutdown
            resp.json = MagicMock(return_value={"spec": spec, "status": recorded})
            return resp

        with patch("httpx.AsyncClient.get", new=fake_get):
            resp = argo_configured_client.get("/acme/optimize/runs/wf-recorded")

        assert (resp.status_code, resp.json()["phase"]) == (200, phase)

    def test_a_run_still_stopping_keeps_argos_phase(self, argo_configured_client):
        """Until Argo finishes it, a shut-down run is still running."""

        async def fake_get(self, url, **kwargs):
            resp = MagicMock()
            resp.status_code = 200
            resp.json = MagicMock(
                return_value={
                    "spec": {**_ACME_SPEC["spec"], "shutdown": "Terminate"},
                    "status": {"phase": "Running"},
                }
            )
            return resp

        with patch("httpx.AsyncClient.get", new=fake_get):
            resp = argo_configured_client.get("/acme/optimize/runs/wf-stopping")

        assert (resp.status_code, resp.json()["phase"]) == (200, "Running")

    def test_pending_due_to_mutex_wait_surfaces_reason(self, argo_configured_client):
        """When Argo records a mutex wait under ``synchronization.mutex.waiting``,
        the status endpoint must propagate it as ``blocked_reason`` so the
        UI can distinguish mutex-pending from ordinary scheduler-pending."""
        client = argo_configured_client

        async def fake_get(self, url, **kwargs):
            resp = MagicMock()
            resp.status_code = 200
            resp.json = MagicMock(
                return_value={
                    **_ACME_SPEC,
                    "status": {
                        "phase": "Pending",
                        "synchronization": {
                            "mutex": {
                                "waiting": [
                                    {
                                        "mutex": "cogniverse/optimize-acme",
                                        "holder": "cogniverse/manual-optimize-gateway-abc",
                                    }
                                ]
                            }
                        },
                    },
                }
            )
            return resp

        with patch("httpx.AsyncClient.get", new=fake_get):
            resp = client.get("/acme/optimize/runs/wf-queued")

        assert resp.status_code == 200
        data = resp.json()
        assert data["phase"] == "Pending"
        assert data["blocked_reason"] is not None
        assert "cogniverse/optimize-acme" in data["blocked_reason"]
        assert "Waiting for another optimization" in data["blocked_reason"]

    def test_pending_without_mutex_wait_returns_no_blocked_reason(
        self, argo_configured_client
    ):
        """Ordinary scheduler-pending (no mutex wait) must NOT produce a
        blocked_reason — the UI would mis-label a cold-start pod
        pull as a concurrency wait."""
        client = argo_configured_client

        async def fake_get(self, url, **kwargs):
            resp = MagicMock()
            resp.status_code = 200
            resp.json = MagicMock(
                return_value={**_ACME_SPEC, "status": {"phase": "Pending"}}
            )
            return resp

        with patch("httpx.AsyncClient.get", new=fake_get):
            resp = client.get("/acme/optimize/runs/wf-cold")

        assert resp.status_code == 200
        assert resp.json()["blocked_reason"] is None

    def test_running_phase_never_returns_blocked_reason(self, argo_configured_client):
        """A Running Workflow cannot be mutex-blocked (it already acquired).
        Even if Argo's older versions accidentally leave synchronization
        metadata around, we must not surface it once the phase flipped."""
        client = argo_configured_client

        async def fake_get(self, url, **kwargs):
            resp = MagicMock()
            resp.status_code = 200
            resp.json = MagicMock(
                return_value={
                    **_ACME_SPEC,
                    "status": {
                        "phase": "Running",
                        "synchronization": {
                            "mutex": {
                                "waiting": [
                                    {"mutex": "cogniverse/optimize-acme", "holder": "x"}
                                ]
                            }
                        },
                    },
                }
            )
            return resp

        with patch("httpx.AsyncClient.get", new=fake_get):
            resp = client.get("/acme/optimize/runs/wf-running")

        assert resp.status_code == 200
        assert resp.json()["blocked_reason"] is None

    def test_pending_with_message_hint_falls_back_to_message_text(
        self, argo_configured_client
    ):
        """Older Argo versions put the wait hint in ``status.message`` instead
        of the structured ``synchronization`` block. The extractor must
        still surface it so users on those versions aren't stuck guessing."""
        client = argo_configured_client

        async def fake_get(self, url, **kwargs):
            resp = MagicMock()
            resp.status_code = 200
            resp.json = MagicMock(
                return_value={
                    **_ACME_SPEC,
                    "status": {
                        "phase": "Pending",
                        "message": "Waiting for cogniverse/optimize-acme lock",
                    },
                }
            )
            return resp

        with patch("httpx.AsyncClient.get", new=fake_get):
            resp = client.get("/acme/optimize/runs/wf-old-argo")

        data = resp.json()
        assert data["blocked_reason"] == "Waiting for cogniverse/optimize-acme lock"


@pytest.mark.unit
@pytest.mark.ci_fast
class TestCancelManualOptimize:
    """POST /optimize/runs/{wf}/cancel proxies ``terminate`` to Argo and
    returns the post-terminate status block."""

    def test_terminates_workflow_and_returns_phase(self, argo_configured_client):
        client = argo_configured_client
        captured: Dict[str, Any] = {}

        async def fake_put(self, url, json=None, **kwargs):
            captured["url"] = url
            captured["json"] = json
            resp = MagicMock()
            resp.status_code = 200
            resp.json = MagicMock(
                return_value={
                    "metadata": {"name": "wf-running"},
                    "status": {
                        "phase": "Failed",
                        "message": "Terminated by user",
                        "startedAt": "2025-01-01T12:00:00Z",
                        "finishedAt": "2025-01-01T12:01:00Z",
                    },
                }
            )
            return resp

        with (
            patch("httpx.AsyncClient.get", new=_acme_get_stub()),
            patch("httpx.AsyncClient.put", new=fake_put),
        ):
            resp = client.post("/acme/optimize/runs/wf-running/cancel")

        assert resp.status_code == 200, resp.text
        assert (
            captured["url"]
            == "http://argo.test:2746/api/v1/workflows/cogniverse/wf-running/stop"
        )
        assert captured["json"] == {"name": "wf-running"}
        data = resp.json()
        assert data["phase"] == "Failed"
        assert data["message"] == "Terminated by user"
        assert data["workflow_name"] == "wf-running"

    def test_404_when_workflow_missing(self, argo_configured_client):
        client = argo_configured_client
        put_calls: List[str] = []

        async def fake_put(self, url, **kwargs):
            put_calls.append(url)
            resp = MagicMock()
            resp.status_code = 200
            resp.json = MagicMock(return_value={"status": {}})
            return resp

        with (
            patch("httpx.AsyncClient.get", new=_acme_get_stub(status_code=404)),
            patch("httpx.AsyncClient.put", new=fake_put),
        ):
            resp = client.post("/acme/optimize/runs/gone/cancel")
        assert resp.status_code == 404
        # A missing Workflow must never reach the terminate action.
        assert put_calls == []

    def test_502_when_argo_returns_error(self, argo_configured_client):
        client = argo_configured_client

        async def fake_put(self, url, **kwargs):
            resp = MagicMock()
            resp.status_code = 500
            resp.text = "down"
            return resp

        with (
            patch("httpx.AsyncClient.get", new=_acme_get_stub()),
            patch("httpx.AsyncClient.put", new=fake_put),
        ):
            resp = client.post("/acme/optimize/runs/wf1/cancel")
        assert resp.status_code == 502

    def test_503_when_argo_not_configured(self, tenant_client):
        client, _cm = tenant_client
        resp = client.post("/acme/optimize/runs/wf/cancel")
        assert resp.status_code == 503


@pytest.mark.unit
@pytest.mark.ci_fast
class TestRetryManualOptimize:
    """POST /optimize/runs/{wf}/retry proxies ``retry`` to Argo (restarts
    only the failed nodes, reusing successful ones)."""

    def test_retry_calls_argo_retry_endpoint(self, argo_configured_client):
        client = argo_configured_client
        captured: Dict[str, Any] = {}

        async def fake_put(self, url, json=None, **kwargs):
            captured["url"] = url
            resp = MagicMock()
            resp.status_code = 200
            resp.json = MagicMock(
                return_value={
                    "metadata": {"name": "wf-failed"},
                    "status": {"phase": "Running"},
                }
            )
            return resp

        with (
            patch("httpx.AsyncClient.get", new=_acme_get_stub()),
            patch("httpx.AsyncClient.put", new=fake_put),
        ):
            resp = client.post("/acme/optimize/runs/wf-failed/retry")

        assert resp.status_code == 200
        # Must hit Argo's /retry (not /terminate).
        assert captured["url"].endswith("/wf-failed/retry")
        assert resp.json()["phase"] == "Running"

    def test_404_when_workflow_missing(self, argo_configured_client):
        client = argo_configured_client
        put_calls: List[str] = []

        async def fake_put(self, url, **kwargs):
            put_calls.append(url)
            resp = MagicMock()
            resp.status_code = 200
            resp.json = MagicMock(return_value={"status": {}})
            return resp

        with (
            patch("httpx.AsyncClient.get", new=_acme_get_stub(status_code=404)),
            patch("httpx.AsyncClient.put", new=fake_put),
        ):
            resp = client.post("/acme/optimize/runs/gone/retry")
        assert resp.status_code == 404
        # A missing Workflow must never reach the retry action.
        assert put_calls == []


@pytest.mark.unit
@pytest.mark.ci_fast
class TestOptimizeTenantIsolation:
    """Tenant isolation for the optimize status/cancel/retry endpoints.

    Each endpoint takes a ``{tenant_id}`` path param and acts on an Argo
    Workflow by name. Without an ownership check, tenant B could read,
    cancel, or retry tenant A's optimization run just by knowing its name.
    The endpoints verify the Workflow was submitted for the path tenant
    (via the raw ``tenant-id`` spec argument, falling back to the sanitized
    ``cogniverse.ai/tenant`` label) and answer 404 otherwise — 404 rather
    than 403 so a caller cannot probe another tenant's run names.
    """

    @staticmethod
    def _workflow(*, tenant_param=None, tenant_label=None, status=None):
        data = {
            "metadata": {"name": "wf-abc"},
            "status": status or {"phase": "Running"},
        }
        if tenant_param is not None:
            data["spec"] = {
                "arguments": {
                    "parameters": [
                        {"name": "mode", "value": "simba"},
                        {"name": "tenant-id", "value": tenant_param},
                    ]
                }
            }
        if tenant_label is not None:
            data["metadata"].setdefault("labels", {})["cogniverse.ai/tenant"] = (
                tenant_label
            )
        return data

    @staticmethod
    def _get_stub(data, status_code=200):
        async def fake_get(self, url, **kwargs):
            resp = MagicMock()
            resp.status_code = status_code
            resp.json = MagicMock(return_value=data)
            resp.text = ""
            return resp

        return fake_get

    @staticmethod
    def _put_spy(calls, status=None):
        async def fake_put(self, url, json=None, **kwargs):
            calls.append(url)
            resp = MagicMock()
            resp.status_code = 200
            resp.json = MagicMock(
                return_value={
                    "metadata": {"name": "wf-abc"},
                    "status": status or {"phase": "Failed"},
                }
            )
            return resp

        return fake_put

    # ---- status ------------------------------------------------------

    def test_status_mismatched_tenant_returns_404(self, argo_configured_client):
        client = argo_configured_client
        wf = self._workflow(tenant_param="acme:acme")
        with patch("httpx.AsyncClient.get", new=self._get_stub(wf)):
            resp = client.get("/evil:evil/optimize/runs/wf-abc")
        assert resp.status_code == 404
        assert resp.json()["detail"] == "Workflow not found"

    def test_status_matching_tenant_returns_status(self, argo_configured_client):
        client = argo_configured_client
        wf = self._workflow(
            tenant_param="acme:acme",
            status={
                "phase": "Running",
                "startedAt": "2025-01-01T12:00:00Z",
                "message": "in progress",
            },
        )
        with patch("httpx.AsyncClient.get", new=self._get_stub(wf)):
            resp = client.get("/acme:acme/optimize/runs/wf-abc")
        assert resp.status_code == 200
        data = resp.json()
        assert data["workflow_name"] == "wf-abc"
        assert data["phase"] == "Running"
        assert data["started_at"] == "2025-01-01T12:00:00Z"
        assert data["message"] == "in progress"

    def test_status_simple_form_path_canonicalizes_to_match(
        self, argo_configured_client
    ):
        client = argo_configured_client
        wf = self._workflow(tenant_param="acme:acme", status={"phase": "Succeeded"})
        with patch("httpx.AsyncClient.get", new=self._get_stub(wf)):
            resp = client.get("/acme/optimize/runs/wf-abc")
        assert resp.status_code == 200
        assert resp.json()["phase"] == "Succeeded"

    def test_status_no_tenant_tag_returns_404(self, argo_configured_client):
        client = argo_configured_client
        wf = self._workflow()  # neither param nor label
        with patch("httpx.AsyncClient.get", new=self._get_stub(wf)):
            resp = client.get("/acme:acme/optimize/runs/wf-abc")
        assert resp.status_code == 404
        assert resp.json()["detail"] == "Workflow not found"

    def test_status_label_fallback_matches_when_param_absent(
        self, argo_configured_client
    ):
        client = argo_configured_client
        wf = self._workflow(tenant_label="acme", status={"phase": "Running"})
        with patch("httpx.AsyncClient.get", new=self._get_stub(wf)):
            resp = client.get("/acme/optimize/runs/wf-abc")
        assert resp.status_code == 200
        assert resp.json()["phase"] == "Running"

    # ---- cancel ------------------------------------------------------

    def test_cancel_mismatched_tenant_404_without_terminate(
        self, argo_configured_client
    ):
        client = argo_configured_client
        wf = self._workflow(tenant_param="acme:acme")
        put_calls: List[str] = []
        with (
            patch("httpx.AsyncClient.get", new=self._get_stub(wf)),
            patch("httpx.AsyncClient.put", new=self._put_spy(put_calls)),
        ):
            resp = client.post("/evil:evil/optimize/runs/wf-abc/cancel")
        assert resp.status_code == 404
        assert resp.json()["detail"] == "Workflow not found"
        assert put_calls == []

    def test_cancel_matching_tenant_stops(self, argo_configured_client):
        client = argo_configured_client
        wf = self._workflow(tenant_param="acme:acme")
        put_calls: List[str] = []
        with (
            patch("httpx.AsyncClient.get", new=self._get_stub(wf)),
            patch("httpx.AsyncClient.put", new=self._put_spy(put_calls)),
        ):
            resp = client.post("/acme:acme/optimize/runs/wf-abc/cancel")
        assert resp.status_code == 200
        assert resp.json()["phase"] == "Failed"
        assert len(put_calls) == 1
        assert put_calls[0].endswith("/wf-abc/stop")

    def test_cancel_no_tenant_tag_404_without_stop(self, argo_configured_client):
        client = argo_configured_client
        wf = self._workflow()
        put_calls: List[str] = []
        with (
            patch("httpx.AsyncClient.get", new=self._get_stub(wf)),
            patch("httpx.AsyncClient.put", new=self._put_spy(put_calls)),
        ):
            resp = client.post("/acme:acme/optimize/runs/wf-abc/cancel")
        assert resp.status_code == 404
        assert put_calls == []

    # ---- retry -------------------------------------------------------

    def test_retry_mismatched_tenant_404_without_retry(self, argo_configured_client):
        client = argo_configured_client
        wf = self._workflow(tenant_param="acme:acme")
        put_calls: List[str] = []
        with (
            patch("httpx.AsyncClient.get", new=self._get_stub(wf)),
            patch(
                "httpx.AsyncClient.put",
                new=self._put_spy(put_calls, status={"phase": "Running"}),
            ),
        ):
            resp = client.post("/evil:evil/optimize/runs/wf-abc/retry")
        assert resp.status_code == 404
        assert resp.json()["detail"] == "Workflow not found"
        assert put_calls == []

    def test_retry_matching_tenant_retries(self, argo_configured_client):
        client = argo_configured_client
        wf = self._workflow(tenant_param="acme:acme")
        put_calls: List[str] = []
        with (
            patch("httpx.AsyncClient.get", new=self._get_stub(wf)),
            patch(
                "httpx.AsyncClient.put",
                new=self._put_spy(put_calls, status={"phase": "Running"}),
            ),
        ):
            resp = client.post("/acme:acme/optimize/runs/wf-abc/retry")
        assert resp.status_code == 200
        assert resp.json()["phase"] == "Running"
        assert len(put_calls) == 1
        assert put_calls[0].endswith("/wf-abc/retry")

    def test_retry_simple_form_path_canonicalizes_to_match(
        self, argo_configured_client
    ):
        client = argo_configured_client
        wf = self._workflow(tenant_param="acme:acme")
        put_calls: List[str] = []
        with (
            patch("httpx.AsyncClient.get", new=self._get_stub(wf)),
            patch(
                "httpx.AsyncClient.put",
                new=self._put_spy(put_calls, status={"phase": "Running"}),
            ),
        ):
            resp = client.post("/acme/optimize/runs/wf-abc/retry")
        assert resp.status_code == 200
        assert len(put_calls) == 1

    def test_retry_no_tenant_tag_404_without_retry(self, argo_configured_client):
        client = argo_configured_client
        wf = self._workflow()
        put_calls: List[str] = []
        with (
            patch("httpx.AsyncClient.get", new=self._get_stub(wf)),
            patch("httpx.AsyncClient.put", new=self._put_spy(put_calls)),
        ):
            resp = client.post("/acme:acme/optimize/runs/wf-abc/retry")
        assert resp.status_code == 404
        assert put_calls == []


_RFC1123_NAME = re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")


class TestCronWorkflowName:
    """CronWorkflow metadata.name must be a valid RFC-1123 resource name.

    Regression: the name was f'tenant-job-{tenant_id}-{job_id}' with the raw
    tenant_id, so a colon-form tenant ('acme:production') produced an
    Argo-illegal name and CronWorkflow creation 4xx'd — scheduled jobs never
    ran. delete used the same raw form, so it could never match either.
    """

    def test_colon_form_tenant_yields_valid_name(self):
        name = tenant._cron_workflow_name("acme:production", "abc123")
        assert ":" not in name
        assert _RFC1123_NAME.match(name), name
        assert name == "tenant-job-acme-production-abc123"

    def test_uppercase_and_underscore_sanitized(self):
        name = tenant._cron_workflow_name("My_Org:Cell_A", "J9")
        assert _RFC1123_NAME.match(name), name

    def test_build_manifest_uses_valid_name_and_label(self):
        manifest = tenant._build_cron_workflow(
            "acme:production", "abc123", "*/5 * * * *", "argo"
        )
        meta = manifest["metadata"]
        assert _RFC1123_NAME.match(meta["name"]), meta["name"]
        assert meta["name"] == tenant._cron_workflow_name("acme:production", "abc123")
        # The tenant label must also be sanitized (no colon).
        assert ":" not in meta["labels"]["tenant"]
        # The raw tenant_id is threaded to the job via the workflow parameter.
        params = {
            p["name"]: p["value"]
            for p in manifest["spec"]["workflowSpec"]["arguments"]["parameters"]
        }
        assert params["tenant-id"] == "acme:production"

    def test_create_and_delete_derive_identical_name(self):
        # Both paths go through the same helper, so a created CronWorkflow can
        # always be located for deletion.
        assert tenant._cron_workflow_name(
            "acme:production", "abc123"
        ) == tenant._cron_workflow_name("acme:production", "abc123")


@pytest.mark.unit
class TestListMemoriesEventLoop:
    async def test_slow_recall_does_not_block_event_loop(self, mock_config_manager):
        """Mem0 recall is a synchronous LLM/vector round trip — the route must
        run it off the loop, or every concurrent request on the worker stalls
        behind each namespace's recall."""
        import asyncio
        import time as _time

        import httpx

        tenant.set_config_manager(mock_config_manager)
        app = FastAPI()
        app.include_router(tenant.router)

        mgr = MagicMock()

        def slow_search(**kwargs):
            _time.sleep(0.2)
            return []

        mgr.search_memory = slow_search
        mgr.get_all_memories = MagicMock(return_value=[])

        ticks = 0

        async def ticker():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.02)
                ticks += 1

        with patch(
            "cogniverse_runtime.routers.tenant.Mem0MemoryManager", return_value=mgr
        ):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                task = asyncio.create_task(ticker())
                resp = await client.get("/acme/memories", params={"q": "cats"})
                task.cancel()

        assert resp.status_code == 200
        assert ticks >= 5, f"event loop starved during recall: {ticks} ticks"

    async def test_slow_get_all_does_not_block_event_loop(self, mock_config_manager):
        """The no-query branch lists every namespace via get_all_memories —
        the same synchronous round trip, and it must also run off the loop."""
        import asyncio
        import time as _time

        import httpx

        tenant.set_config_manager(mock_config_manager)
        app = FastAPI()
        app.include_router(tenant.router)

        mgr = MagicMock()

        def slow_get_all(**kwargs):
            _time.sleep(0.2)
            return []

        mgr.get_all_memories = slow_get_all
        mgr.search_memory = MagicMock(return_value=[])

        ticks = 0

        async def ticker():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.02)
                ticks += 1

        with patch(
            "cogniverse_runtime.routers.tenant.Mem0MemoryManager", return_value=mgr
        ):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                task = asyncio.create_task(ticker())
                resp = await client.get("/acme/memories")
                task.cancel()

        assert resp.status_code == 200
        assert ticks >= 5, f"event loop starved during list: {ticks} ticks"


class TestSharedArgoClient:
    """Argo calls reuse one client per event loop instead of paying TLS-context
    setup and a fresh TCP handshake on every submit."""

    @pytest.mark.asyncio
    async def test_same_loop_reuses_one_client(self):
        from cogniverse_runtime.routers.tenant import _shared_argo_client

        first = await _shared_argo_client()
        second = await _shared_argo_client()
        assert first is second
        assert not first.is_closed

    @pytest.mark.asyncio
    async def test_closed_client_is_rebuilt(self):
        from cogniverse_runtime.routers.tenant import _shared_argo_client

        first = await _shared_argo_client()
        await first.aclose()
        second = await _shared_argo_client()
        assert second is not first
        assert not second.is_closed

    def test_each_loop_gets_its_own_client(self):
        import asyncio

        from cogniverse_runtime.routers.tenant import _shared_argo_client

        # Keep the first loop alive while the second runs — a freed loop's
        # id() can be reused, which would alias the cache keys.
        loop_one = asyncio.new_event_loop()
        try:
            first = loop_one.run_until_complete(_shared_argo_client())
            loop_two = asyncio.new_event_loop()
            try:
                second = loop_two.run_until_complete(_shared_argo_client())
            finally:
                loop_two.close()
        finally:
            loop_one.close()
        assert first is not second


class TestTheAgentAFormOfReplyGoesTo:
    """``GET /agents/route`` through the real route, dispatcher and registry
    over an in-memory config store: the agent a caller that already holds
    the results asks for a summary or a report."""

    @pytest.fixture
    def named(self):
        import dataclasses

        from cogniverse_core.registries.agent_registry import (
            AgentEndpoint,
            AgentRegistry,
        )
        from cogniverse_foundation.config.manager import ConfigManager
        from cogniverse_runtime.agent_dispatcher import AgentDispatcher
        from cogniverse_runtime.routers import agents
        from tests.utils.memory_store import InMemoryConfigStore

        store = InMemoryConfigStore()
        store.initialize()
        config_manager = ConfigManager(store=store)
        registry = AgentRegistry(tenant_id="acme:acme", config_manager=config_manager)
        for name, capability, modalities in (
            ("summarizer_agent", "summarization", ["document", "video"]),
            ("brief_agent", "summarization", ["document"]),
            ("detailed_report_agent", "detailed_report", ["document"]),
        ):
            registry.register_agent(
                AgentEndpoint(
                    name=name,
                    url="http://runtime.test",
                    capabilities=[capability],
                    modalities=modalities,
                )
            )
        app = FastAPI()
        app.include_router(agents.router, prefix="/agents")
        held = agents._dispatcher
        agents._dispatcher = AgentDispatcher(
            agent_registry=registry, config_manager=config_manager, schema_loader=None
        )

        def ask(**route):
            response = TestClient(app).get("/agents/route", params=route)
            return response.status_code, response.json()

        def prefer(tenant_id: str, route_agents: dict) -> None:
            config_manager.set_routing_config(
                dataclasses.replace(
                    config_manager.get_routing_config(tenant_id),
                    route_agents=route_agents,
                )
            )

        ask.prefer = prefer
        ask.dispatcher = agents._dispatcher
        try:
            yield ask
        finally:
            agents._dispatcher = held

    def test_it_is_the_agent_the_tenant_prefers_for_the_source(self, named):
        # With no preference a route goes to its first agent by name.
        before = named(tenant_id="acme:acme", form="summary", source="document")
        named.prefer("acme:acme", {"document:summary": "summarizer_agent"})

        assert before == (
            200,
            {"form": "summary", "source": "document", "agent": "brief_agent"},
        )
        assert [
            named(tenant_id=tenant, form=form, **source)[1]["agent"]
            for tenant, form, source in (
                ("acme:acme", "summary", {"source": "document"}),
                ("acme", "summary", {"source": "document"}),
                ("acme:acme", "summary", {"source": "video"}),
                ("acme:acme", "summary", {}),
                ("acme:acme", "detailed_report", {"source": "document"}),
                ("beta:beta", "summary", {"source": "document"}),
            )
        ] == [
            "summarizer_agent",
            "summarizer_agent",
            "summarizer_agent",
            "brief_agent",
            "detailed_report_agent",
            "brief_agent",
        ]
        assert named(tenant_id="acme:acme", form="summary") == (
            200,
            {"form": "summary", "source": None, "agent": "brief_agent"},
        )

    def test_what_no_agent_serves_is_named_and_what_is_no_route_is_refused(self, named):
        assert named(tenant_id="acme:acme", form="detailed_report", source="video") == (
            404,
            {
                "detail": "No registered agent serves detailed_report for video: "
                "none declares the modality 'video' with the capability "
                "'detailed_report'"
            },
        )
        assert named(tenant_id="acme:acme", form="raw_results") == (
            404,
            {
                "detail": "No registered agent serves raw_results: none declares "
                "the capability 'retrieval'"
            },
        )
        assert [
            (status, [problem["loc"] for problem in body["detail"]])
            for status, body in (
                named(tenant_id="acme:acme", form="summary", source="slides"),
                named(tenant_id="acme:acme", form="essay"),
                named(form="summary"),
            )
        ] == [
            (422, [["query", "source"]]),
            (422, [["query", "form"]]),
            (422, [["query", "tenant_id"]]),
        ]

    def test_a_disabled_agent_is_not_the_forms_agent(self, named):
        from cogniverse_core.registries.agent_registry import NoAgentServesFormError
        from cogniverse_runtime.agent_dispatcher import TenantRoutes

        registry = named.dispatcher._registry

        def of_form(*disabled: str) -> str:
            return TenantRoutes(
                "acme:acme", registry, {}, frozenset(disabled)
            ).agent_of_form("summary")

        assert (of_form(), of_form("brief_agent")) == (
            "brief_agent",
            "summarizer_agent",
        )
        with pytest.raises(NoAgentServesFormError) as raised:
            of_form("brief_agent", "summarizer_agent")
        assert (str(raised.value), raised.value.form) == (
            "No registered agent serves summary: none declares the capability "
            "'summarization'",
            "summary",
        )

    def test_a_registry_that_cannot_be_read_is_unavailable(self, named, monkeypatch):
        from cogniverse_core.registries.agent_registry import (
            AgentRegistryUnavailableError,
        )

        async def unread():
            raise AgentRegistryUnavailableError("the registry store did not answer")

        monkeypatch.setattr(named.dispatcher, "refresh_agent_registry", unread)

        assert named(tenant_id="acme", form="summary", source="document") == (
            503,
            {
                "detail": {
                    "error": "agent_registry_unavailable",
                    "message": "The shared agent registry did not answer; retry.",
                    "failure": "AgentRegistryUnavailableError",
                    "tenant_id": "acme:acme",
                }
            },
        )
