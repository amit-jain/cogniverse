"""Integration tests for ``optimization_cli --mode cleanup`` against the
real Vespa + Mem0 stack.

Pin the contract that the daily-cleanup CronWorkflow exercises end to
end: schema-driven retention is enforced per kind, soft-delete fires at
TTL, hard-delete fires at 2× TTL, ``PERMANENT`` kinds survive
indefinitely. No mocks — the CLI runs against the live ``memory_manager``
fixture (real Mem0, real EmbeddingGemma 2, real LM, real Vespa).
"""

from __future__ import annotations

import os
import time
import uuid
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from cogniverse_core.common.tenant_utils import (
    SYSTEM_TENANT_ID,
    TENANT_DELETIONS_SERVICE,
    clear_tenant_deleted,
    complete_tenant_delete,
    mark_tenant_deleted,
    tenant_is_deleted,
)
from cogniverse_core.memory.manager import Mem0MemoryManager
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_runtime.admin import tenant_manager
from cogniverse_runtime.optimization_cli import (
    CleanupRootError,
    _run_failed,
    run_cleanup,
)
from cogniverse_sdk.interfaces.config_store import ConfigScope

pytestmark = pytest.mark.integration


@pytest.fixture
def cleanup_settings(tmp_path):
    log_dir = tmp_path / "sweep_logs"
    temp_dir = tmp_path / "sweep_temp"
    log_dir.mkdir()
    temp_dir.mkdir()
    return {
        "log_dir": log_dir,
        "temp_dir": temp_dir,
        "temp_retention_days": 1,
        "schemas_dir": "configs/schemas",
        "config_keep_versions": 10,
        "deleted_tenant_retention_days": 7,
    }


@pytest.fixture
def runtime_redis(config_manager, shared_state_redis_url):
    """The Redis the system config names, as the runtime's does."""
    held = config_manager.get_system_config()
    config_manager.set_system_config(replace(held, redis_url=shared_state_redis_url))
    yield shared_state_redis_url
    config_manager.set_system_config(held)


def _seed(
    mm: Mem0MemoryManager,
    *,
    kind: str,
    content: str,
    age_days: float = 0.0,
) -> str:
    """Add one memory with deterministic age via metadata.created_at.

    Mem0 stamps ``created_at`` from a C-level clock that ignores Python
    monkeypatching, so the only deterministic age primitive is to pass
    ``created_at`` in metadata at write time — Mem0 honours it. Same
    pattern the schema e2e tests use.
    """
    meta: dict = {"kind": kind}
    if age_days > 0:
        meta["created_at"] = (
            datetime.now(timezone.utc) - timedelta(days=age_days)
        ).isoformat()
    return mm.add_memory(
        content=content,
        tenant_id=mm.tenant_id,
        agent_name="cleanup_integration_writer",
        metadata=meta,
        infer=False,
    )


def _resolve(mm: Mem0MemoryManager, mid: str) -> dict | None:
    """Fetch a memory by id directly from the live backend."""
    try:
        return mm.memory.get(memory_id=mid)
    except Exception:
        return None


def _metadata_backend(config_manager):
    """The tenant_manager backend ``run_cleanup`` enumerates tenants through."""
    tenant_manager.set_config_manager(config_manager)
    tenant_manager.set_schema_loader(FilesystemSchemaLoader(Path("configs/schemas")))
    return tenant_manager.get_backend()


def _seed_org_and_tenant_rows(backend, org_id: str, tenant_full_id: str) -> None:
    """Real organization + tenant rows so the global sweep enumerates the tenant."""
    now_ms = int(time.time() * 1000)
    backend.create_metadata_document(
        schema="organization_metadata",
        doc_id=org_id,
        fields={
            "org_id": org_id,
            "org_name": "cleanup-integration",
            "created_at": now_ms,
            "created_by": "integration-test",
            "status": "active",
            "tenant_count": 1,
        },
    )
    backend.create_metadata_document(
        schema="tenant_metadata",
        doc_id=tenant_full_id,
        fields={
            "tenant_full_id": tenant_full_id,
            "org_id": org_id,
            "tenant_name": tenant_full_id.split(":", 1)[1],
            "created_at": now_ms,
            "created_by": "integration-test",
            "status": "active",
            "schemas_deployed": [],
        },
    )


def _delete_org_and_tenant_rows(backend, org_id: str, tenant_full_id: str) -> None:
    for schema, doc_id in (
        ("tenant_metadata", tenant_full_id),
        ("organization_metadata", org_id),
    ):
        try:
            backend.delete_metadata_document(schema=schema, doc_id=doc_id)
        except Exception:
            pass


def _mark_deleted_long_ago(store, tenant_id: str) -> None:
    """The marker of a delete that completed 30 days ago."""
    mark_tenant_deleted(store, tenant_id)
    complete_tenant_delete(store, tenant_id)
    config_id = store._create_document_id(
        SYSTEM_TENANT_ID, ConfigScope.SYSTEM, TENANT_DELETIONS_SERVICE, tenant_id
    )
    store.vespa_app.update_data(
        schema=store.schema_name,
        data_id=f"{store.schema_name}::{config_id}::1",
        fields={
            "updated_at": (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
        },
    )


def _deployed_document_types(backend) -> list[str]:
    """The live Vespa application's schema set, read from the config server."""
    return backend.schema_manager.list_deployed_document_types(raise_on_failure=True)


def _summary_matches(result: dict, *, failed: int) -> None:
    statuses = Counter(entry["status"] for entry in result["memory_cleanup"].values())
    assert result["memory_cleanup_summary"] == {
        "completed": statuses["completed"],
        "skipped": statuses["skipped"],
        "failed": failed,
    }, result["memory_cleanup_summary"]
    assert result["tenants_processed"] == len(result["memory_cleanup"])


class TestRunCleanupEnforcesSchemaRetention:
    """The exact retention contract a daily-cleanup workflow must honour."""

    @pytest.mark.asyncio
    async def test_per_tenant_cleanup_keeps_fresh_archives_aging_hard_deletes_stale(
        self, memory_manager, cleanup_settings
    ):
        """Real Mem0: fresh / soft-delete-window / hard-delete-window /
        PERMANENT each verified by exact post-state — no wiring-only checks.

        ``conversation_turn`` retention is 14 days (per
        ``build_default_registry``). The cleanup hook soft-deletes
        memories whose age is between [TTL, 2×TTL] (flips
        metadata.archived=True), hard-deletes memories whose age is >
        2×TTL, and never touches ``PERMANENT`` kinds regardless of age.
        """
        tenant_id = memory_manager.tenant_id

        fresh_id = _seed(
            memory_manager, kind="conversation_turn", content="fresh-turn", age_days=0
        )
        soft_id = _seed(
            memory_manager, kind="conversation_turn", content="soft-turn", age_days=20
        )
        hard_id = _seed(
            memory_manager, kind="conversation_turn", content="hard-turn", age_days=40
        )
        permanent_id = _seed(
            memory_manager,
            kind="tenant_instruction",
            content="rule-stays-forever",
            age_days=999,
        )

        result = await run_cleanup(
            **cleanup_settings,
            tenant_id=tenant_id,
            log_retention_days=7,
            memory_retention_days=30,
        )

        # Wiring: cleanup ran for exactly this tenant, reported completion.
        assert tenant_id in result["memory_cleanup"], (
            f"per-tenant cleanup must report this tenant; got {result['memory_cleanup']!r}"
        )
        outcome = result["memory_cleanup"][tenant_id]
        assert outcome["status"] == "completed", outcome
        assert set(outcome) == {"status", "deleted_by_kind"}, outcome

        # Outcome: exact survivor set + soft-delete state.
        fresh_doc = _resolve(memory_manager, fresh_id)
        soft_doc = _resolve(memory_manager, soft_id)
        hard_doc = _resolve(memory_manager, hard_id)
        perm_doc = _resolve(memory_manager, permanent_id)

        assert fresh_doc is not None, "fresh conversation_turn must survive"
        assert (fresh_doc.get("metadata") or {}).get("archived") in (None, False), (
            f"fresh memory must not be archived; got {fresh_doc!r}"
        )

        assert soft_doc is not None, (
            "conversation_turn aged 20d (between 14d TTL and 28d 2×TTL) "
            "must soft-delete, not hard-delete"
        )
        assert (soft_doc.get("metadata") or {}).get("archived") is True, (
            f"soft-delete window memory must have metadata.archived=True; "
            f"got {soft_doc!r}"
        )

        assert hard_doc is None, (
            f"conversation_turn aged 40d (past 28d 2×TTL) must hard-delete; "
            f"resolver returned {hard_doc!r}"
        )

        assert perm_doc is not None, (
            "tenant_instruction (PERMANENT) must never be touched by cleanup, "
            "even with age 999d"
        )

    @pytest.mark.asyncio
    async def test_global_cleanup_enforces_schema_retention_for_all_real_tenants(
        self,
        memory_manager,
        vespa_instance,
        config_manager,
        cleanup_settings,
        runtime_redis,
    ):
        """tenant_id=None: real backend enumeration via tenant_manager
        helpers; cleanup applied per discovered tenant.

        Seeds a real organization + tenant row in the live metadata
        schemas, plants a hard-delete-window memory under that tenant,
        runs the global cleanup, and asserts the memory is gone —
        outcome, not wiring. Pre-fix the daily-cleanup workflow never
        reached this branch (exited 2 in argparse).
        """
        backend = _metadata_backend(config_manager)
        org_id = "cli_cleanup_org"
        seeded_full_id = f"{org_id}:cli_cleanup_t"
        _seed_org_and_tenant_rows(backend, org_id, seeded_full_id)

        # Plant a hard-deletable memory under the seeded tenant via a
        # live Mem0 instance — the module-scoped ``memory_manager``
        # belongs to a different tenant ("test:unit").
        from tests.utils.llm_config import get_llm_base_url, get_llm_model

        sys_cfg = config_manager.get_system_config()
        embedder_base_url = sys_cfg.inference_service_urls.get("vllm_omni_embed")
        assert embedder_base_url, (
            "config_manager fixture must seed inference_service_urls['vllm_omni_embed']"
        )

        seeded_mm = Mem0MemoryManager(tenant_id=seeded_full_id)
        seeded_mm.initialize(
            backend_host="http://localhost",
            backend_port=vespa_instance["http_port"],
            backend_config_port=vespa_instance["config_port"],
            llm_model=get_llm_model(),
            embedding_model="google/embeddinggemma-2",
            llm_base_url=get_llm_base_url(),
            embedder_base_url=embedder_base_url,
            config_manager=config_manager,
            schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
            auto_create_schema=True,
        )
        hard_id = _seed(
            seeded_mm,
            kind="conversation_turn",
            content="global-cleanup-victim",
            age_days=40,
        )

        try:
            result = await run_cleanup(
                **cleanup_settings,
                tenant_id=None,
                log_retention_days=1,
                memory_retention_days=1,
            )

            assert result["memory_cleanup"][seeded_full_id] == {
                "status": "completed",
                "deleted_by_kind": {"conversation_turn": 1},
            }, result["memory_cleanup"]
            _summary_matches(result, failed=0)
            assert _run_failed(result) is False

            # Real outcome: the hard-delete-window memory is gone.
            assert _resolve(seeded_mm, hard_id) is None, (
                "global cleanup must have hard-deleted the 40d-old "
                "conversation_turn under the seeded tenant"
            )
        finally:
            _delete_org_and_tenant_rows(backend, org_id, seeded_full_id)


class TestRunCleanupOnlyTouchesTenantsWithMemorySchemas:
    """A cleanup pass never creates anything and never flattens a failure."""

    @pytest.mark.asyncio
    async def test_tenant_without_memory_schema_is_skipped_and_nothing_is_deployed(
        self, memory_manager, config_manager, cleanup_settings, runtime_redis
    ):
        backend = _metadata_backend(config_manager)
        org_id = f"cli_cleanup_bare_{uuid.uuid4().hex[:8]}"
        tenant_full_id = f"{org_id}:t1"
        memory_schema = backend.get_tenant_schema_name(tenant_full_id, "agent_memories")
        provenance_schema = backend.get_tenant_schema_name(tenant_full_id, "provenance")

        _seed_org_and_tenant_rows(backend, org_id, tenant_full_id)
        try:
            before = _deployed_document_types(backend)
            assert memory_schema not in before, before
            assert provenance_schema not in before, before
            forgotten = f"cli_cleanup_gone_{uuid.uuid4().hex[:8]}:t1"
            _mark_deleted_long_ago(config_manager.store, forgotten)

            result = await run_cleanup(
                **cleanup_settings,
                tenant_id=None,
                log_retention_days=1,
                memory_retention_days=1,
            )

            after = _deployed_document_types(backend)
            assert after == before, (
                f"cleanup must not change the deployed schema set; "
                f"added={sorted(set(after) - set(before))} "
                f"removed={sorted(set(before) - set(after))}"
            )
            assert result["deleted_tenants"] == {
                "forgotten": 1,
                "pending": [],
                "failed": {},
            }
            assert tenant_is_deleted(config_manager.store, forgotten) is False
            assert result["memory_cleanup"][tenant_full_id] == {
                "status": "skipped",
                "reason": "no memory schema deployed",
            }, result["memory_cleanup"]
            _summary_matches(result, failed=0)
            assert _run_failed(result) is False
        finally:
            _delete_org_and_tenant_rows(backend, org_id, tenant_full_id)

    @pytest.mark.asyncio
    async def test_tenant_whose_cleanup_raises_is_reported_failed_and_fails_the_run(
        self,
        memory_manager,
        config_manager,
        monkeypatch,
        cleanup_settings,
        runtime_redis,
    ):
        backend = _metadata_backend(config_manager)
        org_id = f"cli_cleanup_outage_{uuid.uuid4().hex[:8]}"
        tenant_full_id = f"{org_id}:t1"
        real_schema_exists = backend.schema_exists

        def _schema_exists_with_outage(schema_name, tenant_id=None):
            if tenant_id == tenant_full_id:
                raise ConnectionError("injected: schema registry unreachable")
            return real_schema_exists(schema_name, tenant_id=tenant_id)

        monkeypatch.setattr(backend, "schema_exists", _schema_exists_with_outage)
        _seed_org_and_tenant_rows(backend, org_id, tenant_full_id)
        try:
            before = _deployed_document_types(backend)

            result = await run_cleanup(
                **cleanup_settings,
                tenant_id=None,
                log_retention_days=1,
                memory_retention_days=1,
            )

            assert _deployed_document_types(backend) == before
            assert result["memory_cleanup"][tenant_full_id] == {
                "status": "failed",
                "error": "ConnectionError: injected: schema registry unreachable",
            }, result["memory_cleanup"]
            _summary_matches(result, failed=1)
            assert _run_failed(result) is True
        finally:
            _delete_org_and_tenant_rows(backend, org_id, tenant_full_id)


class TestRunCleanupCoversLogsTempAndConfigVacuum:
    """The daily-cleanup workflow absorbed log rotation, temp file purge,
    and config_metadata version vacuum from the standalone daily-cleanup
    cron the chart didn't previously cover. These tests pin each section
    against real filesystem + real Vespa."""

    @pytest.mark.asyncio
    async def test_log_cleanup_deletes_files_older_than_retention(
        self, memory_manager, tmp_path, cleanup_settings
    ):
        """Files older than ``log_retention_days`` are removed; fresh files survive.

        Real filesystem, real os.unlink — no mock of pathlib or os. The
        test seeds two files with deterministic mtimes via os.utime,
        runs cleanup, then asserts exact survivor set on disk.
        """
        log_dir = tmp_path / "logs"
        log_dir.mkdir()
        stale = log_dir / "stale.log"
        fresh = log_dir / "fresh.log"
        stale.write_text("stale entry")
        fresh.write_text("fresh entry")

        # Backdate stale to 10 days ago; fresh stays "now".
        ten_days_ago = time.time() - 10 * 86400
        os.utime(stale, (ten_days_ago, ten_days_ago))

        cleanup_settings["log_dir"] = log_dir

        result = await run_cleanup(
            **cleanup_settings,
            tenant_id=memory_manager.tenant_id,
            log_retention_days=7,
            memory_retention_days=30,
        )

        assert result["log_cleanup"]["path"] == str(log_dir)
        assert result["log_cleanup"]["scanned"] == 2
        assert result["log_cleanup"]["deleted"] == 1
        assert result["log_cleanup"]["errors"] == []
        assert not stale.exists(), "stale.log (10d old) must be deleted"
        assert fresh.exists(), "fresh.log must survive"

    @pytest.mark.asyncio
    async def test_log_cleanup_rejects_missing_directory(
        self, memory_manager, tmp_path, cleanup_settings
    ):
        """A missing log directory raises before any filesystem cleanup."""
        missing = tmp_path / "no_logs_here"
        marker = cleanup_settings["temp_dir"] / "old.tmp"
        marker.write_text("preserved")
        old = time.time() - 2 * 86400
        os.utime(marker, (old, old))
        cleanup_settings["log_dir"] = missing

        with pytest.raises(CleanupRootError) as exc:
            await run_cleanup(
                **cleanup_settings,
                tenant_id=memory_manager.tenant_id,
                log_retention_days=7,
                memory_retention_days=30,
            )

        assert exc.value.parameter == "log_dir"
        assert str(exc.value) == f"log_dir: not an existing directory: {missing}"
        assert marker.read_text() == "preserved"

    @pytest.mark.asyncio
    async def test_temp_cleanup_deletes_old_temp_files(
        self, memory_manager, tmp_path, cleanup_settings
    ):
        """TEMP_DIR sweep removes files older than TEMP_RETENTION_DAYS."""
        temp_dir = tmp_path / "tmp"
        temp_dir.mkdir()
        old_tmp = temp_dir / "old.tmp"
        new_tmp = temp_dir / "new.tmp"
        old_tmp.write_text("x")
        new_tmp.write_text("y")
        two_days_ago = time.time() - 2 * 86400
        os.utime(old_tmp, (two_days_ago, two_days_ago))

        cleanup_settings["temp_dir"] = temp_dir

        result = await run_cleanup(
            **cleanup_settings,
            tenant_id=memory_manager.tenant_id,
            log_retention_days=7,
            memory_retention_days=30,
        )

        assert result["temp_cleanup"]["path"] == str(temp_dir)
        assert result["temp_cleanup"]["scanned"] == 2
        assert result["temp_cleanup"]["deleted"] == 1
        assert not old_tmp.exists()
        assert new_tmp.exists()

    @pytest.mark.asyncio
    async def test_config_vacuum_prunes_excess_versions(
        self, memory_manager, vespa_instance, cleanup_settings
    ):
        """The config_vacuum section drives ``VespaConfigStore.prune_all_configs``.

        Pre-seed N=15 versions of one config_id with keep_versions=5,
        run cleanup, assert (a) the vacuum section reports the
        dropped count >= 10, and (b) the on-disk version count for
        that config_id is now <= 5.
        """
        from cogniverse_vespa.config.config_store import VespaConfigStore

        store = VespaConfigStore(
            backend_url="http://localhost",
            backend_port=vespa_instance["http_port"],
            keep_versions=100,  # write all 15 without per-write pruning
        )
        for i in range(1, 16):
            store.set_config(
                tenant_id="vac_test",
                scope=ConfigScope.BACKEND,
                service="vacuum_probe",
                config_key="kv",
                config_value={"i": i},
            )

        config_id = store._create_document_id(
            "vac_test", ConfigScope.BACKEND, "vacuum_probe", "kv"
        )
        pre_resp = store.vespa_app.query(
            yql=(
                f"select version from config_metadata "
                f'where config_id contains "{config_id}" '
                f"order by version desc limit 100"
            )
        )
        pre_count = len(list(pre_resp.hits or []))
        assert pre_count == 15, (
            f"setup precondition: expected 15 versions seeded, found {pre_count}"
        )

        cleanup_settings["config_keep_versions"] = 5

        try:
            result = await run_cleanup(
                **cleanup_settings,
                tenant_id=memory_manager.tenant_id,
                log_retention_days=7,
                memory_retention_days=30,
            )

            vacuum = result["config_vacuum"]
            assert vacuum.get("keep_versions") == 5, (
                f"vacuum should respect CONFIG_KEEP_VERSIONS=5; got {vacuum!r}"
            )
            assert vacuum.get("dropped", 0) >= 10, (
                f"15-5=10 stale rows must be dropped; got {vacuum!r}"
            )

            post_resp = store.vespa_app.query(
                yql=(
                    f"select version from config_metadata "
                    f'where config_id contains "{config_id}" '
                    f"order by version desc limit 100"
                )
            )
            surviving = sorted(h["fields"]["version"] for h in post_resp.hits or [])
            assert surviving == [11, 12, 13, 14, 15], (
                f"vacuum must retain exactly the latest 5 versions; got {surviving!r}"
            )
        finally:
            store.delete_config(
                tenant_id="vac_test",
                scope=ConfigScope.BACKEND,
                service="vacuum_probe",
                config_key="kv",
            )


@pytest.mark.asyncio
async def test_a_sweep_that_cannot_reach_redis_fails_the_run_and_keeps_the_marks(
    config_manager, vespa_instance, cleanup_settings
):
    held = config_manager.get_system_config()
    config_manager.set_system_config(
        replace(held, redis_url="redis://127.0.0.1:29079/0")
    )
    kept = f"cli_cleanup_kept_{uuid.uuid4().hex[:8]}:t1"
    _mark_deleted_long_ago(config_manager.store, kept)
    try:
        result = await run_cleanup(
            **cleanup_settings,
            tenant_id=None,
            log_retention_days=1,
            memory_retention_days=1,
        )
        assert result["deleted_tenants"] == {
            "failed": "SharedStateUnavailableError: shared state Redis unavailable "
            "at redis://127.0.0.1:29079/0"
        }
        assert _run_failed({"deleted_tenants": result["deleted_tenants"]}) is True
        assert tenant_is_deleted(config_manager.store, kept) is True
    finally:
        config_manager.set_system_config(held)
        clear_tenant_deleted(config_manager.store, kept)


def test_cleanup_cli_environment_round_trip(config_manager, tmp_path):
    import json
    import subprocess
    import sys

    roots = {name: tmp_path / name for name in ("logs", "scratch")}
    for root in roots.values():
        root.mkdir()
        for name, age_days in (("old", 10), ("retained", 2), ("fresh", 0)):
            path = root / name
            path.write_text(name)
            timestamp = time.time() - age_days * 86400
            os.utime(path, (timestamp, timestamp))
    env = dict(os.environ)
    env.update(
        LOG_DIR=str(roots["logs"]),
        TEMP_DIR=str(roots["scratch"]),
        LOG_RETENTION_DAYS="5",
        MEMORY_RETENTION_DAYS="42",
        TEMP_RETENTION_DAYS="3",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "cogniverse_runtime.optimization_cli",
            "--mode",
            "cleanup",
            "--tenant-id",
            "cleanup:absent",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["log_retention_days"] == 5
    assert report["memory_retention_days"] == 42
    for section, name in (("log_cleanup", "logs"), ("temp_cleanup", "scratch")):
        assert report[section] == {
            "path": str(roots[name]),
            "scanned": 3,
            "deleted": 1,
            "errors": [],
        }
        assert sorted(p.name for p in roots[name].iterdir()) == ["fresh", "retained"]
