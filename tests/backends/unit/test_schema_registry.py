"""
Unit tests for SchemaRegistry.

Tests validation, orchestration logic, and schema tracking without requiring Vespa.
"""

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests

import cogniverse_vespa.config.config_store as config_store_module
from cogniverse_core.registries.exceptions import SchemaRegistryInitializationError
from cogniverse_core.registries.schema_registry import SchemaRegistry
from cogniverse_sdk.interfaces.config_store import ConfigScope
from cogniverse_vespa.config.config_store import VespaConfigStore


class _StoredEntry:
    def __init__(self, config_value, version=1):
        self.config_value = config_value
        self.version = version


class _FakeClock:
    def __init__(self, start: float = 1000.0):
        self._current = start
        self._lock = threading.Lock()

    def monotonic(self) -> float:
        with self._lock:
            return self._current

    def sleep(self, seconds: float) -> None:
        with self._lock:
            self._current += seconds


def _raise_for_status_error(
    *, status_code: int, reason: str, url: str
) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status_code
    response.reason = reason
    response.url = url
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        return exc
    raise AssertionError("response.raise_for_status() must fail")


def _expected_schema_registry_error_message(error: Exception) -> str:
    return (
        "Cannot initialize SchemaRegistry: failed to read schema storage: "
        f"{type(error).__name__}: {error}"
    )


@pytest.fixture
def mock_config_manager():
    """ConfigManager whose store actually persists — set_config writes to a
    backing dict that list_all_configs/get_config read back, so the
    register/deploy → reload round-trip behaves like the real store."""
    backing: dict = {}
    versions: dict = {}
    write_lock = threading.Lock()

    def _set(*, tenant_id, scope, service, config_key, config_value):
        key = (tenant_id, scope, service, config_key)
        backing[key] = config_value
        versions[key] = versions.get(key, 0) + 1

    def _list(*, scope, service):
        return [
            _StoredEntry(v)
            for (_t, sc, sv, _k), v in backing.items()
            if sc == scope and sv == service
        ]

    def _get(*, tenant_id, scope, service, config_key):
        v = backing.get((tenant_id, scope, service, config_key))
        if v is None:
            return None
        return _StoredEntry(v, versions[(tenant_id, scope, service, config_key)])

    def _compare(*, expected_version, **kwargs):
        with write_lock:
            key = (
                kwargs["tenant_id"],
                kwargs["scope"],
                kwargs["service"],
                kwargs["config_key"],
            )
            if versions.get(key, 0) != expected_version:
                return None
            _set(**kwargs)
            return _StoredEntry(kwargs["config_value"], versions[key])

    store = MagicMock()
    store.compare_and_set_config.side_effect = _compare
    store.set_config.side_effect = _set
    store.list_all_configs.side_effect = _list
    store.get_config.side_effect = _get
    # Version-one records (tenant deletion markers) read from the same rows.
    store.get_immutable_config.side_effect = lambda *coordinates: _get(
        **dict(zip(("tenant_id", "scope", "service", "config_key"), coordinates))
    )

    config_manager = MagicMock()
    config_manager.store = store

    def _seed_schema(config_value):
        _set(
            tenant_id=config_value["tenant_id"],
            scope=ConfigScope.SCHEMA,
            service="schema_registry",
            config_key=f"schema_{config_value['base_schema_name']}",
            config_value=config_value,
        )

    config_manager.seed_schema = _seed_schema
    return config_manager


@pytest.fixture
def mock_backend():
    """Mock backend for testing"""
    backend = MagicMock()
    backend.deploy_schemas.return_value = True
    return backend


@pytest.fixture
def mock_schema_loader():
    """Mock schema loader for testing"""
    loader = MagicMock()
    loader.load_schema.return_value = {
        "name": "base_schema",
        "fields": [{"name": "id", "type": "string"}],
    }
    return loader


@pytest.fixture
def schema_registry(mock_config_manager, mock_backend, mock_schema_loader):
    """Create SchemaRegistry with mocked dependencies"""
    return SchemaRegistry(
        config_manager=mock_config_manager,
        backend=mock_backend,
        schema_loader=mock_schema_loader,
    )


class TestSchemaRegistryValidation:
    """Test input validation"""

    def test_validate_tenant_id_valid(self, schema_registry):
        """Test valid tenant IDs pass validation"""
        # Should not raise
        schema_registry._validate_tenant_id("acme")
        schema_registry._validate_tenant_id("tenant_123")
        schema_registry._validate_tenant_id("org:tenant")
        schema_registry._validate_tenant_id("UPPERCASE")

    def test_tenant_id_validation_agrees_with_creation(self, schema_registry):
        """Creation and deploy must AGREE on which ids are valid — no gap that
        lets a created tenant fail at deploy time. Hyphens are rejected by both
        (they can't be Vespa schema-name chars, and sanitizing "-"→"_" would
        collide distinct tenants like acme-corp / acme_corp).
        """
        from cogniverse_runtime.admin.tenant_manager import validate_tenant_name

        for name in ["acme", "tenant_123", "tenant456"]:
            validate_tenant_name(name)  # accepted by creation
            schema_registry._validate_tenant_id(name)  # and by deploy
            schema_registry._validate_tenant_id(f"{name}:{name}")

        for bad in ["my-team", "acme-corp"]:
            with pytest.raises(ValueError, match="only alphanumeric"):
                validate_tenant_name(bad)
            with pytest.raises(ValueError, match="only alphanumeric"):
                schema_registry._validate_tenant_id(bad)

    def test_validate_tenant_id_empty_rejected(self, schema_registry):
        """Test empty tenant_id is rejected"""
        with pytest.raises(ValueError, match="tenant_id is required"):
            schema_registry._validate_tenant_id("")

    def test_validate_tenant_id_invalid_chars_rejected(self, schema_registry):
        """Test tenant_id with truly-illegal characters is rejected"""
        for bad in ["tenant with space", "tenant.with.dot", "tenant/slash"]:
            with pytest.raises(ValueError, match="only alphanumeric"):
                schema_registry._validate_tenant_id(bad)

    def test_validate_tenant_id_wrong_type_rejected(self, schema_registry):
        """Test non-string tenant_id is rejected"""
        with pytest.raises(TypeError, match="tenant_id must be string"):
            schema_registry._validate_tenant_id(123)

    def test_validate_schema_name_valid(self, schema_registry):
        """Test valid schema names pass validation"""
        # Should not raise
        schema_registry._validate_schema_name("video_embeddinggemma2_sv_chunk_30s")
        schema_registry._validate_schema_name("simple_schema")

    def test_validate_schema_name_empty_rejected(self, schema_registry):
        """Test empty schema_name is rejected"""
        with pytest.raises(ValueError, match="schema_name is required"):
            schema_registry._validate_schema_name("")

    def test_validate_schema_name_wrong_type_rejected(self, schema_registry):
        """Test non-string schema_name is rejected"""
        with pytest.raises(TypeError, match="schema_name must be string"):
            schema_registry._validate_schema_name(123)


class TestSchemaRegistryDeployment:
    """Test schema deployment orchestration"""

    def test_deploy_schema_success(
        self, schema_registry, mock_backend, mock_schema_loader, mock_config_manager
    ):
        """Test successful schema deployment"""
        result = schema_registry.deploy_schema("acme", "test_schema")

        # Should return tenant-specific name
        assert result == "test_schema_acme_acme"

        # Should load base schema
        mock_schema_loader.load_schema.assert_called_once_with("test_schema")

        # Should call backend.deploy_schemas with correct structure
        mock_backend.deploy_schemas.assert_called_once()
        call_args = mock_backend.deploy_schemas.call_args[0][0]
        assert len(call_args) == 1  # Only new schema (no existing)
        assert call_args[0]["name"] == "test_schema_acme_acme"
        assert call_args[0]["tenant_id"] == "acme:acme"
        assert call_args[0]["base_schema_name"] == "test_schema"

        writes = mock_config_manager.store.compare_and_set_config.call_args_list
        assert [call.kwargs["service"] for call in writes] == [
            "schema_deployment_intents",
            "schema_registry",
            "schema_deployment_intents",
        ]
        prepared = writes[0].kwargs["config_value"]
        registered = writes[1].kwargs["config_value"]
        completed = writes[2].kwargs["config_value"]
        assert prepared["registration"] == registered
        assert completed == {**prepared, "state": "complete"}
        assert prepared["state"] == "pending"

    def test_deploy_schema_includes_existing_schemas(
        self, mock_config_manager, mock_backend, mock_schema_loader
    ):
        """Test that deployment includes all existing schemas"""
        mock_config_manager.seed_schema(
            {
                "tenant_id": "existing_tenant",
                "base_schema_name": "existing_schema",
                "full_schema_name": "existing_schema_existing_tenant",
                "schema_definition": '{"name": "existing_schema_existing_tenant"}',
                "deployment_time": "2024-01-01T00:00:00",
                "config": {},
            }
        )

        registry = SchemaRegistry(
            config_manager=mock_config_manager,
            backend=mock_backend,
            schema_loader=mock_schema_loader,
        )

        registry.deploy_schema("new_tenant", "new_schema")

        # Should deploy both existing + new
        call_args = mock_backend.deploy_schemas.call_args[0][0]
        assert len(call_args) == 2

        # First should be existing
        assert call_args[0]["name"] == "existing_schema_existing_tenant"
        assert call_args[0]["tenant_id"] == "existing_tenant"

        # Second should be new (tenant_id canonicalized to org:tenant)
        assert call_args[1]["name"] == "new_schema_new_tenant_new_tenant"
        assert call_args[1]["tenant_id"] == "new_tenant:new_tenant"

    def test_deploy_schema_idempotent(self, schema_registry):
        """Test deploying same schema twice is idempotent"""
        # First deployment
        result1 = schema_registry.deploy_schema("acme", "test_schema")

        # Second deployment (should skip since exists)
        result2 = schema_registry.deploy_schema("acme", "test_schema")

        assert result1 == result2
        assert result1 == "test_schema_acme_acme"

    def test_deploy_schema_redeploys_when_tracked_name_is_legacy(
        self, schema_registry, mock_backend
    ):
        """A tracking record from before tenant-id canonicalization carries
        the single-suffix name — deploy must NOT short-circuit on it, or it
        returns a schema name Vespa never deployed."""
        schema_registry.register_schema(
            tenant_id="acme",
            base_schema_name="test_schema",
            full_schema_name="test_schema_acme",  # legacy single suffix
            schema_definition="{}",
        )
        mock_backend.reset_mock()

        result = schema_registry.deploy_schema("acme", "test_schema")

        assert result == "test_schema_acme_acme"
        mock_backend.deploy_schemas.assert_called_once()

    def test_deploy_schema_force_flag_bypasses_exists_check(
        self, schema_registry, mock_backend
    ):
        """Test force=True redeploys even if schema exists"""
        # First deployment
        schema_registry.deploy_schema("acme", "test_schema")

        # Reset mock
        mock_backend.reset_mock()

        # Second deployment with force=True should redeploy
        result = schema_registry.deploy_schema("acme", "test_schema", force=True)

        assert result == "test_schema_acme_acme"
        # Should have called backend again
        mock_backend.deploy_schemas.assert_called_once()

    def test_deploy_schema_validates_inputs(self, schema_registry):
        """Test that deploy_schema validates inputs"""
        # Invalid tenant_id (space is illegal; hyphens are allowed now)
        with pytest.raises(ValueError, match="only alphanumeric"):
            schema_registry.deploy_schema("tenant invalid", "schema")

        # Empty schema_name
        with pytest.raises(ValueError, match="schema_name is required"):
            schema_registry.deploy_schema("tenant", "")

    def test_deploy_schema_backend_failure_raises(self, schema_registry, mock_backend):
        """Test that backend deployment failure raises exception"""
        mock_backend.deploy_schemas.return_value = False

        with pytest.raises(Exception, match="Backend failed to deploy"):
            schema_registry.deploy_schema("acme", "test_schema")

    def test_deploy_schema_schema_load_failure_raises(
        self, schema_registry, mock_schema_loader
    ):
        """Test that schema load failure raises exception"""
        mock_schema_loader.load_schema.side_effect = FileNotFoundError(
            "Schema not found"
        )

        with pytest.raises(Exception, match="Failed to load base schema"):
            schema_registry.deploy_schema("acme", "nonexistent_schema")

    def test_deploy_schema_requires_backend(
        self, mock_config_manager, mock_schema_loader
    ):
        """Test that backend is required at construction time (fail fast)"""
        # Backend must be provided at construction - cannot be None
        with pytest.raises(ValueError, match="backend is required"):
            SchemaRegistry(
                config_manager=mock_config_manager,
                backend=None,  # No backend - should fail at construction
                schema_loader=mock_schema_loader,
            )

    def test_deploy_schema_requires_schema_loader(
        self, mock_config_manager, mock_backend
    ):
        """Test that schema_loader is required at construction time (fail fast)"""
        # Schema loader must be provided at construction - cannot be None
        with pytest.raises(ValueError, match="schema_loader is required"):
            SchemaRegistry(
                config_manager=mock_config_manager,
                backend=mock_backend,
                schema_loader=None,  # No loader - should fail at construction
            )


class TestDeletedTenantDeploys:
    """A tenant marked deleted gets no schema deployed, whichever side of the
    deploy decision the delete lands on."""

    @staticmethod
    def _mark_deleted(config_manager, tenant_id):
        config_manager.store.set_config(
            tenant_id="__system__",
            scope=ConfigScope.SYSTEM,
            service="tenant_deletions",
            config_key=tenant_id,
            config_value={"deleted": True},
        )

    def test_a_deleted_tenant_is_refused_before_anything_is_journaled(
        self, schema_registry, mock_backend, mock_config_manager
    ):
        from cogniverse_core.common.tenant_utils import TenantDeletedError

        self._mark_deleted(mock_config_manager, "acme:acme")

        with pytest.raises(TenantDeletedError) as caught:
            schema_registry.deploy_schema("acme", "test_schema")

        assert caught.value.tenant_id == "acme:acme"
        mock_backend.deploy_schemas.assert_not_called()
        assert mock_config_manager.store.compare_and_set_config.call_args_list == []

    def test_a_delete_landing_after_the_decision_is_refused_under_the_lease(
        self, schema_registry, mock_backend, mock_config_manager
    ):
        """The marker is re-read under the backend's deploy lease, before it
        activates: a delete that marked the tenant after this deploy decided
        stops it there."""
        from cogniverse_core.common.tenant_utils import TenantDeletedError

        activated = []

        def deploy_under_lease(schemas):
            self._mark_deleted(mock_config_manager, "acme:acme")
            schema_registry.confirm_decided_revisions(schemas)
            activated.append([schema["name"] for schema in schemas])
            return True

        mock_backend.deploy_schemas.side_effect = deploy_under_lease

        with pytest.raises(TenantDeletedError) as caught:
            schema_registry.deploy_schema("acme", "test_schema")

        assert caught.value.tenant_id == "acme:acme"
        assert activated == []
        writes = mock_config_manager.store.compare_and_set_config.call_args_list
        # The journaled intent is retired; no registration was written.
        assert [call.kwargs["service"] for call in writes] == [
            "schema_deployment_intents",
            "schema_deployment_intents",
        ]
        assert writes[1].kwargs["config_value"]["state"] == "absent"


class TestSchemaRegistryTracking:
    """Test schema tracking operations"""

    def test_get_tenant_schemas_empty(self, schema_registry):
        """Test getting schemas for tenant with no schemas"""
        schemas = schema_registry.get_tenant_schemas("new_tenant")
        assert schemas == []

    def test_get_tenant_schemas_returns_only_tenant_schemas(self, schema_registry):
        """Test that get_tenant_schemas returns only schemas for specified tenant"""
        # Deploy for multiple tenants
        schema_registry.deploy_schema("tenant_a", "schema1")
        schema_registry.deploy_schema("tenant_b", "schema2")
        schema_registry.deploy_schema("tenant_a", "schema3")

        # Get tenant_a schemas
        schemas_a = schema_registry.get_tenant_schemas("tenant_a")
        assert len(schemas_a) == 2
        base_names = {s.base_schema_name for s in schemas_a}
        assert base_names == {"schema1", "schema3"}

        # Get tenant_b schemas
        schemas_b = schema_registry.get_tenant_schemas("tenant_b")
        assert len(schemas_b) == 1
        assert schemas_b[0].base_schema_name == "schema2"

    def test_schema_exists_returns_true_when_exists(self, schema_registry):
        """Test schema_exists returns True for deployed schema"""
        schema_registry.deploy_schema("acme", "test_schema")

        assert schema_registry.schema_exists("acme", "test_schema") is True

    def test_schema_exists_returns_false_when_not_exists(self, schema_registry):
        """Test schema_exists returns False for non-existent schema"""
        assert schema_registry.schema_exists("acme", "nonexistent") is False

    def test_schema_exists_tenant_isolation(self, schema_registry):
        """Test schema_exists respects tenant isolation"""
        schema_registry.deploy_schema("tenant_a", "schema1")

        # Should exist for tenant_a
        assert schema_registry.schema_exists("tenant_a", "schema1") is True

        # Should not exist for tenant_b
        assert schema_registry.schema_exists("tenant_b", "schema1") is False

    def test_schema_exists_sees_a_peer_registration_on_miss(
        self, mock_config_manager, mock_backend, mock_schema_loader, schema_registry
    ):
        """A schema deployed by another process (a peer registry on the same
        store) is visible without a restart: a cache miss re-reads storage."""
        assert schema_registry.schema_exists("acme", "agent_memories") is False

        peer = SchemaRegistry(
            config_manager=mock_config_manager,
            backend=mock_backend,
            schema_loader=mock_schema_loader,
        )
        peer.deploy_schema("acme", "agent_memories")

        assert schema_registry.schema_exists("acme", "agent_memories") is True
        assert schema_registry.get_tenant_schemas("acme")[0].full_schema_name == (
            peer.get_tenant_schemas("acme")[0].full_schema_name
        )

    def test_schema_exists_miss_reload_outage_raises(self, schema_registry):
        """A storage outage during the miss read is not 'schema missing'."""
        schema_registry._config_manager.store.get_config.side_effect = ConnectionError(
            "config store unreachable"
        )
        with pytest.raises(SchemaRegistryInitializationError, match="unreachable"):
            schema_registry.schema_exists("acme", "never_deployed")

    def test_schema_exists_miss_reads_only_this_tenants_row(
        self, schema_registry, mock_config_manager
    ):
        """The miss reads the tenant's row for the schema, not every row.

        The whole-store read parses every tenant's schema definition, so a
        tenant that legitimately lacks a schema paid it on every request and
        held the GIL for its duration.
        """
        schema_registry.deploy_schema("acme", "document_text")
        schema_registry.deploy_schema("other", "document_text")
        store = mock_config_manager.store
        store.list_all_configs.reset_mock()
        store.get_config.reset_mock()

        assert schema_registry.schema_exists("acme", "document_visual") is False

        store.list_all_configs.assert_not_called()
        assert [call.kwargs for call in store.get_config.call_args_list] == [
            {
                "tenant_id": "acme:acme",
                "scope": ConfigScope.SCHEMA,
                "service": "schema_registry",
                "config_key": "schema_document_visual",
            }
        ]

    def test_schema_exists_hit_reads_only_the_tenants_row(self, schema_registry):
        """A schema this registry holds is still read from its stored row: a
        peer process may have dropped it. Only that row is read."""
        schema_registry.deploy_schema("acme", "test_schema")
        schema_registry._config_manager.store.list_all_configs.reset_mock()
        schema_registry._config_manager.store.get_config.reset_mock()

        assert schema_registry.schema_exists("acme", "test_schema") is True
        schema_registry._config_manager.store.list_all_configs.assert_not_called()
        assert [
            call.kwargs
            for call in schema_registry._config_manager.store.get_config.call_args_list
        ] == [
            {
                "tenant_id": "acme:acme",
                "scope": ConfigScope.SCHEMA,
                "service": "schema_registry",
                "config_key": "schema_test_schema",
            }
        ]

    def test_register_schema_adds_to_tracking(self, schema_registry):
        """Test register_schema adds schema to in-memory tracking"""
        schema_registry.register_schema(
            tenant_id="acme",
            base_schema_name="test_schema",
            full_schema_name="test_schema_acme_acme",
            schema_definition='{"name": "test_schema_acme_acme"}',
            config={"profile": "test"},
        )

        # Should be tracked
        assert schema_registry.schema_exists("acme", "test_schema") is True

        # Should be in tenant schemas
        schemas = schema_registry.get_tenant_schemas("acme")
        assert len(schemas) == 1
        assert schemas[0].full_schema_name == "test_schema_acme_acme"
        assert schemas[0].config == {"profile": "test"}

    def test_unregister_schema_removes_from_tracking(
        self, schema_registry, mock_config_manager
    ):
        """Test unregister_schema removes schema from tracking"""
        # Register first
        schema_registry.register_schema(
            tenant_id="acme",
            base_schema_name="test_schema",
            full_schema_name="test_schema_acme_acme",
            schema_definition='{"name": "test_schema_acme_acme"}',
        )

        assert schema_registry.schema_exists("acme", "test_schema") is True

        # Unregister
        schema_registry.unregister_schema("acme", "test_schema")

        # Should be removed
        assert schema_registry.schema_exists("acme", "test_schema") is False

        # Should have marked schema as deleted in store
        # Called twice: once for register, once for unregister
        assert mock_config_manager.store.set_config.call_count == 2


class TestSchemaRegistryInitialization:
    """Test SchemaRegistry initialization"""

    def test_requires_config_manager(self, mock_backend, mock_schema_loader):
        """Test that ConfigManager is required"""
        with pytest.raises(ValueError, match="config_manager is required"):
            SchemaRegistry(
                config_manager=None,
                backend=mock_backend,
                schema_loader=mock_schema_loader,
            )

    def test_requires_backend(self, mock_config_manager, mock_schema_loader):
        """Test that backend is required"""
        with pytest.raises(ValueError, match="backend is required"):
            SchemaRegistry(
                config_manager=mock_config_manager,
                backend=None,
                schema_loader=mock_schema_loader,
            )

    def test_requires_schema_loader(self, mock_config_manager, mock_backend):
        """Test that schema_loader is required"""
        with pytest.raises(ValueError, match="schema_loader is required"):
            SchemaRegistry(
                config_manager=mock_config_manager,
                backend=mock_backend,
                schema_loader=None,
            )

    def test_load_schemas_retries_are_owned_by_store_without_compounding(
        self, monkeypatch
    ):
        clock = _FakeClock()
        monkeypatch.setattr(
            config_store_module,
            "time",
            SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep),
            raising=False,
        )

        attempts = config_store_module._CONFIG_STORE_READ_MAX_ATTEMPTS
        url = "http://localhost:8080/document/v1/config_metadata/config_metadata/docid/"
        failure = _raise_for_status_error(
            status_code=500,
            reason="Server Error",
            url=url,
        )
        outcomes = [failure for _ in range(attempts)]
        calls = {"count": 0}

        def _get(*_args, **_kwargs):
            index = calls["count"]
            calls["count"] += 1
            raise outcomes[index] if index < len(outcomes) else outcomes[-1]

        store = VespaConfigStore(vespa_app=SimpleNamespace(url="http://localhost:8080"))
        store.list_all_configs = MagicMock(wraps=store.list_all_configs)
        monkeypatch.setattr(requests, "get", _get)

        with pytest.raises(SchemaRegistryInitializationError) as exc_info:
            SchemaRegistry(
                config_manager=SimpleNamespace(store=store),
                backend=object(),
                schema_loader=object(),
            )

        store_error = exc_info.value.__cause__
        assert store.list_all_configs.call_count == 1
        assert calls["count"] == attempts
        assert isinstance(store_error, RuntimeError)
        assert str(store_error) == (
            "Failed to read Vespa config visit after "
            f"{attempts} attempts over "
            f"{sum(config_store_module._config_store_visit_backoff_seconds(a) for a in range(1, attempts)):.3f}s: "
            f"{type(failure).__name__}: {failure}"
        )
        assert str(exc_info.value) == _expected_schema_registry_error_message(
            store_error
        )

    def test_load_schemas_does_not_retry_non_transient_failure(self, monkeypatch):
        url = "http://localhost:8080/document/v1/config_metadata/config_metadata/docid/"
        failure = _raise_for_status_error(
            status_code=400,
            reason="Bad Request",
            url=url,
        )
        store = MagicMock()
        store.list_all_configs.side_effect = failure

        with pytest.raises(SchemaRegistryInitializationError) as exc_info:
            SchemaRegistry(
                config_manager=SimpleNamespace(store=store),
                backend=object(),
                schema_loader=object(),
            )

        assert store.list_all_configs.call_count == 1
        assert exc_info.value.__cause__ is failure
        assert str(exc_info.value) == _expected_schema_registry_error_message(failure)

    def test_load_schemas_returns_empty_registry_without_retry(self, monkeypatch):
        store = MagicMock()
        store.list_all_configs.return_value = []
        registry = SchemaRegistry(
            config_manager=SimpleNamespace(store=store),
            backend=object(),
            schema_loader=object(),
        )

        assert store.list_all_configs.call_count == 1
        assert registry._schemas == {}

    def test_load_schemas_treats_missing_registry_404_as_empty(self, monkeypatch):
        clock = _FakeClock()
        monkeypatch.setattr(
            config_store_module,
            "time",
            SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep),
            raising=False,
        )

        url = "http://localhost:8080/document/v1/config_metadata/config_metadata/docid/"
        failure = _raise_for_status_error(
            status_code=404,
            reason="Not Found",
            url=url,
        )
        calls = {"count": 0}

        def _get(*_args, **_kwargs):
            calls["count"] += 1
            raise failure

        store = VespaConfigStore(vespa_app=SimpleNamespace(url="http://localhost:8080"))
        store.list_all_configs = MagicMock(wraps=store.list_all_configs)
        monkeypatch.setattr(requests, "get", _get)
        registry = SchemaRegistry(
            config_manager=SimpleNamespace(store=store),
            backend=object(),
            schema_loader=object(),
        )

        assert calls["count"] == 1
        assert store.list_all_configs.call_count == 1
        assert registry._schemas == {}

    def test_concurrent_initializations_serialize_storage_reads(self):
        active = 0
        max_active = 0
        calls = 0
        state_lock = threading.Lock()

        def _list_all_configs(*, scope, service):
            nonlocal active, max_active, calls
            with state_lock:
                calls += 1
                active += 1
                max_active = max(max_active, active)
            try:
                import time

                time.sleep(0.05)
                return []
            finally:
                with state_lock:
                    active -= 1

        store = MagicMock()
        store.list_all_configs.side_effect = _list_all_configs
        config_manager = SimpleNamespace(store=store)
        backend = object()
        schema_loader = object()
        thread_count = 4
        start = threading.Barrier(thread_count)
        results = []
        errors = []
        results_lock = threading.Lock()

        def _build() -> None:
            start.wait(timeout=5)
            try:
                registry = SchemaRegistry(
                    config_manager=config_manager,
                    backend=backend,
                    schema_loader=schema_loader,
                )
            except Exception as exc:  # noqa: BLE001 - collected for exact assertion
                with results_lock:
                    errors.append(exc)
            else:
                with results_lock:
                    results.append(registry)

        threads = [threading.Thread(target=_build) for _ in range(thread_count)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)

        assert errors == []
        assert len(results) == len(threads)
        assert calls == len(threads)
        assert max_active == 1

    def test_loads_schemas_from_storage_on_init(
        self, mock_config_manager, mock_backend, mock_schema_loader
    ):
        """Test that existing schemas are loaded from ConfigManager on init"""
        # Tenant_id stored in canonical org:tenant form — matches what
        # register_schema's canonical-id normalization produces today.
        mock_config_manager.seed_schema(
            {
                "tenant_id": "acme:acme",
                "base_schema_name": "schema1",
                "full_schema_name": "schema1_acme_acme",
                "schema_definition": '{"name": "schema1_acme_acme"}',
                "deployment_time": "2024-01-01T00:00:00",
                "config": {},
            }
        )
        mock_config_manager.seed_schema(
            {
                "tenant_id": "startup:startup",
                "base_schema_name": "schema2",
                "full_schema_name": "schema2_startup_startup",
                "schema_definition": '{"name": "schema2_startup_startup"}',
                "deployment_time": "2024-01-01T00:00:00",
                "config": {},
            }
        )

        registry = SchemaRegistry(
            config_manager=mock_config_manager,
            backend=mock_backend,
            schema_loader=mock_schema_loader,
        )

        # Should have loaded both schemas — schema_exists canonicalizes
        # the lookup tenant so the bare-form arg resolves the same.
        assert registry.schema_exists("acme", "schema1") is True
        assert registry.schema_exists("startup", "schema2") is True


class TestReloadReflectsDeletions:
    """A storage refresh must reflect peer deletions, not just additions.

    _load_schemas_from_storage rebuilt the dict additively, so a schema
    deleted from storage by a peer instance lingered in memory after reload
    and was even re-collected by _get_all_schemas for redeploy.
    """

    @staticmethod
    def _entry(tenant_id, base):
        class _E:
            config_value = {
                "tenant_id": tenant_id,
                "base_schema_name": base,
                "full_schema_name": f"{base}_{tenant_id}",
                "schema_definition": {"name": base},
                "deployment_time": "2026-01-01T00:00:00",
            }

        return _E()

    def test_reload_drops_schema_deleted_from_storage(
        self, mock_backend, mock_schema_loader
    ):
        store = MagicMock()
        store.list_all_configs.return_value = [
            self._entry("acme", "video"),
            self._entry("acme", "audio"),
        ]
        config_manager = MagicMock()
        config_manager.store = store

        registry = SchemaRegistry(
            config_manager=config_manager,
            backend=mock_backend,
            schema_loader=mock_schema_loader,
        )
        assert {s.base_schema_name for s in registry._get_all_schemas()} == {
            "video",
            "audio",
        }

        # Peer deletes "audio" from storage.
        store.list_all_configs.return_value = [self._entry("acme", "video")]

        assert {s.base_schema_name for s in registry._get_all_schemas()} == {"video"}


class TestSchemaRegistryDeployRace:
    """deploy_schema under concurrent first-touch for the same/different
    tenants. The already-deployed short-circuit is re-checked INSIDE the
    deploy lock and the complete-schema-list snapshot is taken INSIDE it,
    so a race can neither run the global redeploy twice nor deploy a stale
    list that drops a concurrently-registered schema."""

    def test_concurrent_first_deploys_run_global_redeploy_once(
        self, schema_registry, mock_backend
    ):
        import threading
        import time

        deploys: list = []
        start = threading.Barrier(2)

        def _deploy(schemas):
            deploys.append([s["name"] for s in schemas])
            time.sleep(0.05)
            return True

        mock_backend.deploy_schemas.side_effect = _deploy

        results: list = []
        errors: list = []

        def _call():
            start.wait(timeout=5)
            try:
                results.append(schema_registry.deploy_schema("acme", "base_schema"))
            except Exception as exc:  # noqa: BLE001 — collected for assertion
                errors.append(exc)

        threads = [threading.Thread(target=_call) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert errors == []
        assert results == ["base_schema_acme_acme", "base_schema_acme_acme"]
        assert len(deploys) == 1, f"global redeploy ran {len(deploys)}x: {deploys}"
        assert deploys[0] == ["base_schema_acme_acme"]

    def test_concurrent_deploys_of_distinct_tenants_never_drop_a_schema(
        self, schema_registry, mock_backend
    ):
        """deploy_schemas ships the COMPLETE cross-tenant list — whichever
        concurrent deploy lands second must include the first one's schema,
        or the second global redeploy silently removes it from the backend."""
        import threading
        import time

        deploys: list = []
        start = threading.Barrier(2)

        def _deploy(schemas):
            deploys.append(sorted(s["name"] for s in schemas))
            time.sleep(0.05)
            return True

        mock_backend.deploy_schemas.side_effect = _deploy

        errors: list = []

        def _call(tenant):
            start.wait(timeout=5)
            try:
                schema_registry.deploy_schema(tenant, "base_schema")
            except Exception as exc:  # noqa: BLE001 — collected for assertion
                errors.append(exc)

        threads = [
            threading.Thread(target=_call, args=("acme",)),
            threading.Thread(target=_call, args=("globex",)),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert errors == []
        assert len(deploys) == 2
        assert deploys[0] in (
            ["base_schema_acme_acme"],
            ["base_schema_globex_globex"],
        )
        assert deploys[1] == ["base_schema_acme_acme", "base_schema_globex_globex"], (
            "second deploy shipped a stale list — it would drop the first "
            "tenant's just-deployed schema from the backend"
        )


class TestDeployedStateIsReadFromTheStore:
    """Whether a tenant schema is deployed is answered from the stored
    registry row, never from what this registry held: another process (a
    runtime worker or replica, the CLI, a migration job) may have dropped or
    registered the schema since."""

    @staticmethod
    def _registries(store):
        from cogniverse_foundation.config.manager import ConfigManager

        def registry():
            return SchemaRegistry(ConfigManager(store=store), MagicMock(), MagicMock())

        return registry(), registry()

    @staticmethod
    def _register(registry, tenant_id="acme:acme", base="test_schema"):
        registry.register_schema(
            tenant_id=tenant_id,
            base_schema_name=base,
            full_schema_name=f"{base}_{tenant_id.replace(':', '_')}",
            schema_definition='{"name": "x"}',
        )

    def test_a_drop_by_another_process_reads_as_not_deployed(self):
        from tests.utils.memory_store import InMemoryConfigStore

        store = InMemoryConfigStore()
        serving, peer = self._registries(store)
        self._register(serving)
        assert serving.schema_exists("acme:acme", "test_schema") is True

        peer.unregister_schema("acme:acme", "test_schema")

        assert serving.schema_exists("acme:acme", "test_schema") is False
        assert ("acme:acme", "test_schema") not in serving._schemas

    def test_a_registration_by_another_process_reads_as_deployed(self):
        from tests.utils.memory_store import InMemoryConfigStore

        store = InMemoryConfigStore()
        serving, peer = self._registries(store)
        assert serving.schema_exists("acme:acme", "test_schema") is False

        self._register(peer)

        assert serving.schema_exists("acme:acme", "test_schema") is True

    def test_an_unreadable_store_raises_instead_of_answering_deployed(self):
        from cogniverse_sdk.interfaces.config_store import ConfigStoreUnavailableError
        from tests.utils.memory_store import InMemoryConfigStore

        store = InMemoryConfigStore()
        serving, _ = self._registries(store)
        self._register(serving)

        def unavailable(*args, **kwargs):
            raise ConfigStoreUnavailableError("config store did not answer")

        store.get_config = unavailable
        with pytest.raises(SchemaRegistryInitializationError) as caught:
            serving.schema_exists("acme:acme", "test_schema")
        assert str(caught.value) == (
            "Cannot tell whether 'test_schema' is deployed for tenant "
            "'acme:acme': failed to read schema storage: "
            "ConfigStoreUnavailableError: config store did not answer"
        )

    def test_concurrent_checks_each_see_a_peer_drop(self):
        """Eight threads check the same schema at once after a peer process
        dropped it: every one answers not deployed."""
        from tests.utils.memory_store import InMemoryConfigStore

        store = InMemoryConfigStore()
        serving, peer = self._registries(store)
        self._register(serving)
        assert serving.schema_exists("acme:acme", "test_schema") is True
        peer.unregister_schema("acme:acme", "test_schema")
        barrier = threading.Barrier(8)
        answers = []
        lock = threading.Lock()

        def check():
            barrier.wait(timeout=30)
            answer = serving.schema_exists("acme:acme", "test_schema")
            with lock:
                answers.append(answer)

        threads = [threading.Thread(target=check) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        assert answers == [False] * 8
