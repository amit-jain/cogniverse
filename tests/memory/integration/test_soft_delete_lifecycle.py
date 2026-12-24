"""soft-delete lifecycle: archive at TTL, restore, hard-delete at 2x TTL.

this was missing soft-delete entirely: the lifecycle
scheduler hard-deleted at TTL with no restore window. The plan
required ``archived: bool`` with a 90-day undelete window before hard
delete; default reads filter archived; admin restore endpoint surfaces
the soft-deleted record.

This test verifies, against real Vespa:

  * a memory past its kind's TTL but before 2x TTL has its
    ``metadata.archived=true`` flipped (NOT hard-deleted);
  * default reads (search + get_all) hide archived memories;
  * ``include_archived=True`` surfaces them for admin tooling;
  * ``restore_archived_memory`` clears the flag and the memory
    reappears in default reads;
  * a memory past 2x TTL is hard-deleted by the next tick.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from cogniverse_core.factories.backend_factory import BackendFactory
from cogniverse_core.memory.manager import Mem0MemoryManager
from cogniverse_core.memory.schema import (
    KnowledgeSchema,
    Pinnable,
    Retention,
    Sensitivity,
    build_default_registry,
)
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import BackendConfig, SystemConfig
from cogniverse_vespa.backend import VespaBackend
from cogniverse_vespa.config.config_store import VespaConfigStore
from tests.utils.http_fault_proxy import InterceptFaultProxy
from tests.utils.llm_config import get_llm_base_url, get_llm_model
from tests.utils.vespa_test_helpers import make_config_manager

pytestmark = pytest.mark.integration

TENANT = "test_tenant"
AGENT = "h8_lifecycle"
KIND = "h8_ephemeral"


def _registry_with_short_ttl() -> "object":
    """Registry where ``h8_ephemeral`` has a 1-day TTL — easy synthetic ageing."""
    reg = build_default_registry()
    reg.register(
        KnowledgeSchema(
            kind=KIND,
            retention=Retention.EPHEMERAL_DAYS,
            retention_days=1,  # TTL=1 day, hard-delete at 2 days
            sensitivity=Sensitivity.TENANT_PRIVATE,
            pinnable_by=Pinnable.TENANT_ADMIN,
            provenance_required=False,
            default_trust=0.5,
        ),
        replace=True,
    )
    return reg


@pytest.fixture(scope="module")
def lifecycle_mm(shared_memory_vespa, text_embedder_url):
    Mem0MemoryManager._instances.clear()
    config_store = VespaConfigStore(
        backend_url="http://localhost",
        backend_port=shared_memory_vespa["http_port"],
    )
    cm = ConfigManager(store=config_store)
    cm.set_system_config(
        SystemConfig(
            backend_url="http://localhost",
            backend_port=shared_memory_vespa["http_port"],
            inference_service_urls={"vllm_omni_embed": text_embedder_url},
        )
    )
    mm = Mem0MemoryManager(tenant_id=TENANT)
    mm.initialize(
        backend_host="http://localhost",
        backend_port=shared_memory_vespa["http_port"],
        backend_config_port=shared_memory_vespa["config_port"],
        base_schema_name="agent_memories",
        llm_model=get_llm_model(),
        embedding_model="google/embeddinggemma-2",
        llm_base_url=get_llm_base_url(),
        embedder_base_url=text_embedder_url,
        auto_create_schema=False,
        config_manager=cm,
        schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
        knowledge_registry=_registry_with_short_ttl(),
    )
    yield mm
    try:
        mm.clear_agent_memory(TENANT, AGENT)
    except Exception:
        pass
    Mem0MemoryManager._instances.clear()


def _seed_aged(mm, content: str, age_days: float) -> str:
    """Seed a memory whose created_at is back-dated by age_days."""
    backdated = datetime.now(timezone.utc) - timedelta(days=age_days)
    return mm.add_memory(
        content=content,
        tenant_id=TENANT,
        agent_name=AGENT,
        metadata={
            "kind": KIND,
            "created_at": backdated.isoformat(),
        },
        infer=False,
    )


@contextmanager
def _store_refusing(mm, vespa, monkeypatch, refused_method: str, refused_path: str):
    """The manager's memory store over a Vespa that answers 503 to one kind of
    request and forwards the rest."""

    def refuse(method, path, body):
        if method == refused_method and path.startswith(refused_path):
            return 503, {"message": "store is down"}
        return None

    with InterceptFaultProxy(f"http://localhost:{vespa['http_port']}", refuse) as proxy:
        backend = BackendFactory.create_backend_with_dependencies(
            backend_class=VespaBackend,
            backend_config=BackendConfig(
                backend_type="vespa",
                url="http://localhost",
                port=proxy.port,
                tenant_id=TENANT,
            ),
            config_manager=make_config_manager(vespa),
            schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
            backend_init_config={"config_port": vespa["config_port"]},
        )
        try:
            with monkeypatch.context() as patched:
                patched.setattr(
                    mm.memory.vector_store, "_resolve_backend", lambda: backend
                )
                yield
        finally:
            backend.close()


def test_an_update_the_store_refuses_raises_and_keeps_the_old_text(
    lifecycle_mm, shared_memory_vespa, monkeypatch
):
    mm = lifecycle_mm
    mid = _seed_aged(mm, "the pump runs at noon", age_days=0)
    store = mm.memory.vector_store
    change = {"data": "the pump runs at dusk"}

    with _store_refusing(mm, shared_memory_vespa, monkeypatch, "PUT", "/document/v1/"):
        with pytest.raises(
            RuntimeError, match=f"^the backend did not store memory {mid}$"
        ):
            store.update(vector_id=mid, vector=None, payload=change)
    assert mm.memory.get(mid)["memory"] == "the pump runs at noon"

    store.update(vector_id=mid, vector=None, payload=change)
    assert mm.memory.get(mid)["memory"] == "the pump runs at dusk"


class TestSoftDeleteCycle:
    def test_past_ttl_under_2x_archives_not_deletes(self, lifecycle_mm):
        mm = lifecycle_mm
        # 1.5 days old: past TTL=1 but under 2*TTL=2 → archive.
        mid = _seed_aged(mm, "h8 archive me", age_days=1.5)
        assert mid

        deleted_by_kind = mm.cleanup_with_schema(_registry_with_short_ttl())
        # The archive bucket is named "{kind}:archived" by the lifecycle hook.
        assert deleted_by_kind.get(f"{KIND}:archived", 0) >= 1, (
            f"memory at age 1.5*TTL should be archived (not hard-deleted); "
            f"got buckets={deleted_by_kind!r}"
        )

        # Default read MUST hide it.
        default = mm.get_all_memories(tenant_id=TENANT, agent_name=AGENT)
        assert not any(str(r.get("id")) == mid for r in default), (
            "archived memory must not appear in default get_all_memories"
        )

        # Admin read with include_archived=True surfaces it.
        with_archived = mm.get_all_memories(
            tenant_id=TENANT, agent_name=AGENT, include_archived=True
        )
        archived_row = next((r for r in with_archived if str(r.get("id")) == mid), None)
        assert archived_row is not None, (
            "include_archived=True must surface the soft-deleted memory; "
            f"got rows={[r.get('id') for r in with_archived]!r}"
        )
        meta = archived_row.get("metadata") or {}
        assert meta.get("archived") is True
        assert meta.get("archived_at"), (
            "archived_at timestamp missing on the soft-deleted record"
        )

    def test_restore_clears_archived_flag(self, lifecycle_mm):
        mm = lifecycle_mm
        # Reuse archived state from previous test if present, else create.
        with_archived = mm.get_all_memories(
            tenant_id=TENANT, agent_name=AGENT, include_archived=True
        )
        archived_rows = [
            r
            for r in with_archived
            if (r.get("metadata") or {}).get("archived") is True
        ]
        if not archived_rows:
            mid = _seed_aged(mm, "h8 restore-me-too", age_days=1.5)
            mm.cleanup_with_schema(_registry_with_short_ttl())
            with_archived = mm.get_all_memories(
                tenant_id=TENANT, agent_name=AGENT, include_archived=True
            )
            archived_rows = [
                r
                for r in with_archived
                if (r.get("metadata") or {}).get("archived") is True
                and str(r.get("id")) == mid
            ]
        assert archived_rows, "test setup failed to produce an archived memory"
        mid = str(archived_rows[0].get("id"))

        ok = mm.restore_archived_memory(mid)
        assert ok is True, "restore must report success on an archived memory"

        # After restore, it shows up in default reads again.
        default = mm.get_all_memories(tenant_id=TENANT, agent_name=AGENT)
        restored = next((r for r in default if str(r.get("id")) == mid), None)
        assert restored is not None, (
            f"restored memory {mid} must reappear in default reads"
        )
        meta = restored.get("metadata") or {}
        assert "archived" not in meta or meta.get("archived") is not True
        assert "archived_at" not in meta

    def test_restore_finds_a_memory_older_than_one_default_page(self, lifecycle_mm):
        """mem0 returns the newest 100 rows unless told otherwise; an archived
        memory with 105 newer ones is still restored."""
        mm = lifecycle_mm
        mid = _seed_aged(mm, "archived long before the others", age_days=1.5)
        mm.cleanup_with_schema(_registry_with_short_ttl())
        assert mm._read_metadata(mm.memory.get(mid))["archived"] is True
        for i in range(105):
            _seed_aged(mm, f"newer note {i}", age_days=0)

        assert mm.restore_archived_memory(mid) is True
        assert "archived" not in mm._read_metadata(mm.memory.get(mid))

    @pytest.mark.parametrize(
        "failing", [("POST", "/search/"), ("PUT", "/document/v1/")]
    )
    def test_restore_raises_when_the_store_fails(
        self, lifecycle_mm, shared_memory_vespa, monkeypatch, failing
    ):
        """A store that cannot be read or written is not a memory that does not
        exist: restore raises, the memory stays archived, a repeat restores it."""
        mm = lifecycle_mm
        mid = _seed_aged(mm, f"archived before the {failing[0]} outage", age_days=1.5)
        mm.cleanup_with_schema(_registry_with_short_ttl())
        assert mm._read_metadata(mm.memory.get(mid))["archived"] is True

        with _store_refusing(mm, shared_memory_vespa, monkeypatch, *failing):
            with pytest.raises(RuntimeError) as raised:
                mm.restore_archived_memory(mid)
        assert str(raised.value).startswith(
            f"Failed to restore memory {mid} for tenant {TENANT}"
        )
        assert mm._read_metadata(mm.memory.get(mid))["archived"] is True

        assert mm.restore_archived_memory(mid) is True

    def test_restore_unknown_memory_returns_false(self, lifecycle_mm):
        assert lifecycle_mm.restore_archived_memory("no-such-id") is False

    def test_past_2x_ttl_hard_deletes(self, lifecycle_mm):
        mm = lifecycle_mm
        # 3 days old: past 2*TTL=2 → hard-delete.
        mid = _seed_aged(mm, "h8 hard delete me", age_days=3.0)
        assert mid

        deleted_by_kind = mm.cleanup_with_schema(_registry_with_short_ttl())
        # Hard-delete bucket uses the bare kind name.
        assert deleted_by_kind.get(KIND, 0) >= 1, (
            f"memory at age 3*TTL should be hard-deleted; got buckets={deleted_by_kind!r}"
        )

        # Even include_archived doesn't surface it — it's gone.
        full = mm.get_all_memories(
            tenant_id=TENANT, agent_name=AGENT, include_archived=True
        )
        assert not any(str(r.get("id")) == mid for r in full), (
            "hard-deleted memory must not appear under include_archived=True either"
        )

    def test_a_retention_archive_keeps_a_content_update_made_after_the_sweep_read(
        self, lifecycle_mm, monkeypatch
    ):
        """A leased update landing between the sweep's read and its archive keeps
        its content: the archive writes only the flag, on the current metadata."""
        mm = lifecycle_mm
        memory_id = _seed_aged(mm, "h8 the ferry leaves at nine", age_days=1.5)
        get_all = mm.memory.get_all
        updated = []

        def sweep_read_then_peer_update(*args, **kwargs):
            rows = get_all(*args, **kwargs)
            if not updated:
                updated.append(
                    mm.update_memory(
                        memory_id=memory_id,
                        content="h8 the ferry leaves at ten",
                        tenant_id=TENANT,
                        agent_name=AGENT,
                    )
                )
            return rows

        monkeypatch.setattr(mm.memory, "get_all", sweep_read_then_peer_update)

        archived = mm.cleanup_with_schema(_registry_with_short_ttl())

        assert updated == [True]
        assert archived.get(f"{KIND}:archived", 0) >= 1
        stored = mm.memory.get(memory_id)
        assert stored["memory"] == "h8 the ferry leaves at ten"
        assert stored["metadata"]["archived"] is True
        assert stored["metadata"]["kind"] == KIND
        mm.delete_memory(memory_id, tenant_id=TENANT, agent_name=AGENT)


class _ArchiveSpyVectorStore:
    def __init__(self):
        self.update_calls: list[dict] = []

    def update(self, vector_id, vector=None, payload=None):
        self.update_calls.append(
            {"vector_id": vector_id, "vector": vector, "payload": payload}
        )


class _ArchiveSpyMemory:
    """Mem0 stand-in exposing the partial-update store and recording any
    (forbidden) ``Memory.update`` call — that path re-embeds the text."""

    def __init__(self, rows):
        self._rows = rows
        self.vector_store = _ArchiveSpyVectorStore()
        self.reembedding_update_calls: list[str] = []

    def get_all(self, user_id=None, limit=100):
        return {"results": self._rows[:limit]}

    def get(self, memory_id):
        return next((row for row in self._rows if row["id"] == memory_id), None)

    def update(self, memory_id=None, data=None, metadata=None):
        self.reembedding_update_calls.append(memory_id)


def _spy_mm() -> Mem0MemoryManager:
    Mem0MemoryManager._instances.clear()
    mm = Mem0MemoryManager(tenant_id="archive_spy")
    mm._initialized = True
    mm.tenant_id = "archive_spy"
    mm.config = None
    mm._knowledge_registry = None
    return mm


@pytest.mark.unit
@pytest.mark.ci_fast
class TestArchiveRestoreDoNotReembed:
    """Archive and restore only toggle ``metadata.archived`` — the text is
    unchanged, so they must route through the vector store's partial update
    (``vector=None`` keeps the stored embedding) instead of Mem0's
    ``Memory.update``, which re-embeds the text over HTTP on every call."""

    def test_archive_flips_flag_without_reembedding(self):
        mm = _spy_mm()
        spy = _ArchiveSpyMemory(
            [{"id": "m1", "memory": "the fact", "metadata": {"kind": "external_doc"}}]
        )
        mm.memory = spy

        mm._archive_memory("m1")

        assert spy.reembedding_update_calls == [], (
            "archive must not call Memory.update — that re-embeds the text"
        )
        assert len(spy.vector_store.update_calls) == 1
        call = spy.vector_store.update_calls[0]
        assert call["vector_id"] == "m1"
        assert call["vector"] is None, "vector=None keeps the stored embedding"
        assert "data" not in call["payload"], "the stored text is left as it is"
        md = call["payload"]["metadata"]
        assert md["archived"] is True
        assert md["archived_at"]
        assert md["kind"] == "external_doc", "existing metadata keys survive"

    def test_restore_clears_flag_without_reembedding(self):
        mm = _spy_mm()
        archived_row = {
            "id": "m1",
            "memory": "the fact",
            "metadata": {
                "kind": "external_doc",
                "archived": True,
                "archived_at": "2026-01-01T00:00:00+00:00",
            },
        }
        spy = _ArchiveSpyMemory([archived_row])
        mm.memory = spy

        assert mm.restore_archived_memory("m1") is True

        assert spy.reembedding_update_calls == [], (
            "restore must not call Memory.update — that re-embeds the text"
        )
        assert len(spy.vector_store.update_calls) == 1
        call = spy.vector_store.update_calls[0]
        assert call["vector"] is None
        assert call["payload"]["data"] == "the fact"
        md = call["payload"]["metadata"]
        assert "archived" not in md, "restore clears the archived flag"
        assert "archived_at" not in md
        assert md["kind"] == "external_doc"


@pytest.mark.unit
@pytest.mark.ci_fast
def test_flip_falls_back_to_memory_update_without_partial_store():
    """The safety net: a Mem0 memory whose vector store exposes no partial
    update() must still archive via Memory.update (re-embedding accepted as
    the fallback cost) — this branch never executed anywhere."""

    class _NoUpdateStore:
        pass

    class _FallbackMemory:
        def __init__(self):
            self.vector_store = _NoUpdateStore()
            self.update_calls = []

        def update(self, memory_id=None, data=None, metadata=None):
            self.update_calls.append((memory_id, data, metadata))

    mm = _spy_mm()
    mm.memory = _FallbackMemory()

    assert mm._flip_metadata_no_reembed("m1", "text", {"archived": True}) is True
    assert mm.memory.update_calls == [("m1", "text", {"archived": True})]


def test_archive_without_a_partial_update_store_falls_back_with_the_current_text():
    """With no partial-update store, archive falls back to Memory.update, which
    embeds its text: it must pass the text read inside the lease, never None."""

    class _NoUpdateStore:
        pass

    class _FallbackMemory:
        def __init__(self):
            self.vector_store = _NoUpdateStore()
            self.update_calls = []

        def get(self, memory_id):
            return {
                "id": memory_id,
                "memory": "the current fact",
                "metadata": {"kind": "k"},
            }

        def update(self, memory_id=None, data=None, metadata=None):
            self.update_calls.append((memory_id, data, metadata))

    mm = _spy_mm()
    mm.memory = _FallbackMemory()

    assert mm._archive_memory("m1") is True

    ((memory_id, data, metadata),) = mm.memory.update_calls
    assert (memory_id, data) == ("m1", "the current fact")
    assert metadata["kind"] == "k"
    assert metadata["archived"] is True
